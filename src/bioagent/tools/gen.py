"""Generative-model tools (heritage `gen`): latent encoders, likelihood-based atypicality scorers,
scANVI label transfer, and generation experiments (augmentation ablation, synthesis fidelity).

Agreed scope: the vector models (PPCA, VAE, flow, GPLVM, GAN, DDPM, CTGAN/TVAE) run on
low-dimensional embeddings (PCA / LSI / CLIP vectors, at most `MAX_DIM` columns), never on raw
pixels or peaks; scVI / scANVI run on RNA counts restricted to highly variable genes selected on the
training cells. Every model is fitted on the training split; outputs cover all samples.

Model code is ported from genagent (`AI_agent_for_generative_models/src/genagent/models/`), reduced
to the vector case; each class names its source file. Atypicality scorers share one evaluation:
a synthetic stress test (feature-wise permuted test rows injected as off-manifold samples) and,
when a QC score is wired in, the rank correlation with it.
"""

from __future__ import annotations

import contextlib
import copy
import datetime
import logging
import math

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import Artifact, ToolContext, ToolError, ToolResult, tool
from ..utils import Deadline, batches, device, seed_everything

MAX_DIM = 1024            # vector models take embeddings, not raw features
FLOW_MAX_DIM = 256        # spline flows get slow and unstable beyond this
PATIENCE = 25             # epochs without holdout improvement before early stopping (VAE, flow)
GENERATORS = ("cvae", "ctgan", "tvae", "gan", "ddpm", "flow", "ppca")
UNLABELED = "__unlabeled__"


# ===================================================================== input helpers

def _embedding(inputs: dict, slot: str = "embedding", max_dim: int = MAX_DIM) -> np.ndarray:
    """Dense float32 embedding from an input slot; rejects raw high-dimensional features."""
    a = inputs[slot]
    X = np.asarray(a.data, dtype=np.float32)
    if X.ndim != 2:
        raise ToolError(f"input '{slot}' must be a 2-D embedding (got shape {X.shape})")
    if X.shape[1] > max_dim:
        raise ToolError(f"input '{slot}' has {X.shape[1]} dimensions; generative models here run on low-dimensional "
                        f"embeddings (<= {max_dim}). Reduce first (e.g. PCA / LSI / CLIP embedding).")
    if not np.isfinite(X).all():
        raise ToolError(f"input '{slot}' contains NaN or infinite values")
    return X


def _src_meta(a: Artifact, method: str, **extra) -> dict:
    m = {k: a.meta[k] for k in ("modality", "modalities") if k in a.meta}
    m.update(method=method, **extra)
    return m


def _rna_counts(ctx: ToolContext, a: Artifact, n_hvg: int) -> tuple[sp.csr_matrix, np.ndarray]:
    """RNA counts restricted to `n_hvg` highly variable genes chosen on the training cells."""
    from ..features import select_hvg

    if a.type != "counts" or a.meta.get("kind") != "rna_counts":
        raise ToolError("scVI-family tools need raw RNA counts (a `counts` artifact with kind rna_counts, "
                        "e.g. data:rna); for ATAC or processed matrices use an embedding-based tool")
    X = sp.csr_matrix(a.data, dtype=np.float32)
    if X.nnz and not np.allclose(X.data[:10000], np.round(X.data[:10000])):
        raise ToolError("RNA counts must be raw integer counts (scVI's negative-binomial likelihood)")
    genes = select_hvg(X, min(int(n_hvg), X.shape[1]), ctx.train_idx)
    return sp.csr_matrix(X[:, genes]), genes


def _eval_rows(ctx: ToolContext) -> tuple[np.ndarray, str]:
    """Held-out rows used as the real reference of the stress test (test split, else validation)."""
    for name, idx in (("test", ctx.test_idx), ("val", ctx.val_idx)):
        if len(idx) >= 10:
            return idx, name
    raise ToolError("the stress test needs at least 10 held-out (test or validation) samples")


def _holdout(n: int, rng: np.random.Generator, frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Split training rows into fit / checkpoint-selection rows (no held-out split is touched)."""
    perm = rng.permutation(n)
    k = int(round(frac * n)) if n >= 50 else 0
    return np.sort(perm[k:]), np.sort(perm[:k])


class _Scaler:
    """Per-dimension standardization with training statistics."""

    def __init__(self, X: np.ndarray):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6

    def fwd(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)

    def inv(self, Z):
        return (Z * self.sd + self.mu).astype(np.float32)


@contextlib.contextmanager
def _deadline_epochs(module, deadline: Deadline):
    """Make a library's `tqdm(range(epochs))` loop stop once the deadline expires (ctgan has no hook)."""

    class _Iter:
        def __init__(self, it, **_):
            self.it = it

        def __iter__(self):
            for k, i in enumerate(self.it):
                if k > 0 and deadline.expired():
                    break
                yield i

        def set_description(self, *a, **k):
            pass

    orig = module.tqdm
    module.tqdm = _Iter
    try:
        yield
    finally:
        module.tqdm = orig


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# ===================================================================== networks
# ported from genagent models/nets.py (MLP, ResBlock, MLPDenoiser, VectorVAENet)

class MLP(nn.Module):
    def __init__(self, d_in, d_out, widths, act_out=None, layernorm=False):
        super().__init__()
        layers, d = [], d_in
        for w in widths:
            layers += [nn.Linear(d, w)] + ([nn.LayerNorm(w)] if layernorm else []) + [nn.LeakyReLU(0.2)]
            d = w
        layers.append(nn.Linear(d, d_out))
        if act_out is not None:
            layers.append(act_out)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    """Pre-norm residual MLP block; the time+label embedding modulates every block (FiLM)."""

    def __init__(self, width, cdim):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, width), nn.Linear(width, width)
        self.cond = nn.Linear(cdim, 2 * width)

    def forward(self, h, c):
        scale, shift = self.cond(c).chunk(2, -1)
        x = self.norm(h) * (1 + scale) + shift
        return h + self.fc2(F.silu(self.fc1(F.silu(x))))


class MLPDenoiser(nn.Module):
    """Noise predictor for vectors: sinusoidal time features plus a label embedding modulate every block."""

    def __init__(self, dim, n_embed, width=256, depth=4, cdim=128):
        super().__init__()
        self.cdim = cdim
        self.inp = nn.Linear(dim, width)
        self.lab = nn.Embedding(n_embed, cdim)
        self.tmlp = nn.Sequential(nn.Linear(cdim, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        self.blocks = nn.ModuleList([ResBlock(width, cdim) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def forward(self, x, t, lab):
        half = self.cdim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
        a = t.float()[:, None] * freqs[None]
        c = self.tmlp(torch.cat([a.sin(), a.cos()], 1)) + self.lab(lab)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, c)
        return self.out(h)


class VectorVAENet(nn.Module):
    """MLP encoder/decoder with a label embedding (index n_classes = null label) fed to both."""

    def __init__(self, d, n_embed, latent, width, depth=2):
        super().__init__()
        widths = [width] * depth
        self.emb = nn.Embedding(n_embed, 16)
        self.enc = MLP(d + 16, 2 * latent, widths, layernorm=True)
        self.dec = MLP(latent + 16, d, widths[::-1], layernorm=True)
        self.log_sigma = nn.Parameter(torch.zeros(d))   # per-dimension Gaussian scale

    def encode(self, x, lab):
        mu, lv = self.enc(torch.cat([x, self.emb(lab)], 1)).chunk(2, -1)
        return mu, lv.clamp(-10, 10)

    def decode(self, z, lab):
        return self.dec(torch.cat([z, self.emb(lab)], 1))


def _lab(n_classes: int, y, n: int, dev) -> torch.Tensor:
    """Class indices for a batch; the null index (n_classes) when no labels are given."""
    if y is None:
        return torch.full((n,), n_classes, dtype=torch.long, device=dev)
    return torch.as_tensor(np.asarray(y), dtype=torch.long, device=dev)


# ===================================================================== models (vector case)

class PPCA:
    """Probabilistic PCA (Tipping & Bishop 1999) in closed form; ported from genagent models/ppca.py.
    With labels: class-specific means, shared W and sigma^2 fitted to the pooled within-class covariance."""

    def __init__(self, n_components: int = 10, seed: int = 0):
        self.q0, self.seed = int(n_components), seed

    def fit(self, E: np.ndarray, y: np.ndarray | None = None, n_classes: int = 0, deadline=None):
        E = np.asarray(E, np.float64)
        n, d = E.shape
        q = int(max(1, min(self.q0, d - 1, n - 1)))
        self.mu = E.mean(0)
        self.mu_c = None
        if y is not None and n_classes:
            self.mu_c = np.stack([E[y == c].mean(0) if np.any(y == c) else self.mu for c in range(n_classes)])
            self.freq = np.bincount(y, minlength=n_classes) / len(y)
            R = E - self.mu_c[y]
        else:
            R = E - self.mu
        # Leading eigenpairs of S = R^T R / n from the smaller Gram matrix
        if n >= d:
            S = R.T @ R / n
            trace = float(np.trace(S))
            lam, U = np.linalg.eigh(S)
            lam, U = lam[::-1][:q], U[:, ::-1][:, :q]
        else:
            trace = float((R ** 2).sum() / n)
            _, s, Vt = np.linalg.svd(R / np.sqrt(n), full_matrices=False)
            lam, U = s[:q] ** 2, Vt[:q].T
        # sigma^2 = mean of the discarded eigenvalues; W = U (Lambda - sigma^2 I)^(1/2)
        self.sigma2 = max((trace - lam.sum()) / max(d - q, 1), 1e-8)
        self.lam = np.maximum(lam, self.sigma2)
        self.U, self.q, self.d = U, q, d
        self.W = U * np.sqrt(self.lam - self.sigma2)
        self.explained = float(lam.sum() / trace) if trace > 0 else 0.0
        return self

    def _log_density(self, E, mean):
        """log N(x; mean, W W^T + sigma^2 I) via the eigenstructure (no d x d inverse)."""
        r = E - mean
        proj = r @ self.U
        maha = ((r ** 2).sum(1) - (proj ** 2 * (1 - self.sigma2 / self.lam)).sum(1)) / self.sigma2
        logdet = np.log(self.lam).sum() + (self.d - self.q) * np.log(self.sigma2)
        return -0.5 * (self.d * np.log(2 * np.pi) + logdet + maha)

    def log_likelihood(self, E):
        from scipy.special import logsumexp

        E = np.asarray(E, np.float64)
        if self.mu_c is None:
            return self._log_density(E, self.mu)
        lp = np.stack([self._log_density(E, self.mu_c[c]) + np.log(max(self.freq[c], 1e-12))
                       for c in range(len(self.mu_c))])
        return logsumexp(lp, axis=0)

    def encode(self, E):
        # Posterior mean (W^T W + sigma^2 I)^-1 W^T (x - mu)
        R = np.asarray(E, np.float64) - self.mu
        M = self.W.T @ self.W + self.sigma2 * np.eye(self.q)
        return np.linalg.solve(M, self.W.T @ R.T).T.astype(np.float32)

    def sample(self, n, y=None):
        rng = np.random.default_rng(self.seed + 29)
        mean = self.mu_c[np.asarray(y)] if (y is not None and self.mu_c is not None) else self.mu
        E = mean + rng.standard_normal((n, self.q)) @ self.W.T + np.sqrt(self.sigma2) * rng.standard_normal((n, self.d))
        return E.astype(np.float32)


class CVAE:
    """(Conditional) VAE with a Gaussian likelihood and learned per-dimension scale on standardized
    vectors; ported from genagent models/cvae.py (tabular branch without categorical blocks).
    Labels are dropped to the null class with probability 0.1 so label-free encoding stays in distribution."""

    def __init__(self, d, n_classes=0, latent_dim=10, width=128, depth=2, beta=1.0, kl_warmup=0.25, seed=0):
        self.d, self.k, self.latent, self.beta, self.warm_frac, self.seed = d, n_classes, latent_dim, beta, kl_warmup, seed
        self.net = VectorVAENet(d, n_classes + 1, latent_dim, width, depth).to(device())

    def _loss(self, x, lab):
        mu, lv = self.net.encode(x, lab)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        out = self.net.decode(z, lab)
        ls = self.net.log_sigma
        rec = (0.5 * ((x - out) / ls.exp()) ** 2 + ls + 0.5 * math.log(2 * math.pi)).sum(1)
        kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)
        return rec, kl

    def fit(self, X, y=None, deadline=None, epochs=200, batch_size=128, lr=1e-3, X_hold=None, y_hold=None):
        dev = device()
        deadline = deadline or Deadline(None)
        Xt = torch.as_tensor(X)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        warm = max(1, int(self.warm_frac * epochs))
        best, best_state, ep, best_ep, self.val_curve = float("inf"), None, 0, 0, []
        for ep in range(1, epochs + 1):
            self.net.train()
            beta = self.beta * min(1.0, ep / warm)   # linear KL warm-up against early posterior collapse
            perm = torch.randperm(len(Xt))
            for sl in batches(len(Xt), batch_size):
                idx = perm[sl]
                x = Xt[idx].to(dev)
                lab = _lab(self.k, y[idx.numpy()] if y is not None else None, len(idx), dev)
                drop = torch.rand(len(idx), device=dev) < 0.1
                lab = torch.where(drop, torch.full_like(lab, self.k), lab)
                rec, kl = self._loss(x, lab)
                loss = (rec + beta * kl).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if deadline.expired():
                    break
            if X_hold is not None and len(X_hold):
                # Keep the best held-out (training-internal) checkpoint after the warm-up
                v = float(self.neg_elbo(X_hold, y_hold, n_mc=1).mean())
                self.val_curve.append(v)
                if v < best and ep >= warm:
                    best, best_state, best_ep = v, copy.deepcopy(self.net.state_dict()), ep
                elif ep >= warm and ep - best_ep >= PATIENCE:   # early stopping on the internal holdout
                    break
            if deadline.expired():
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self.epochs_run, self.best_hold = ep, (best if math.isfinite(best) else None)
        return self

    @torch.no_grad()
    def neg_elbo(self, X, y=None, n_mc: int = 8) -> np.ndarray:
        """Negative ELBO per sample (Monte Carlo average over `n_mc` latent draws)."""
        dev = device()
        self.net.eval()
        out = []
        for sl in batches(len(X), 2048):
            x = torch.as_tensor(X[sl]).to(dev)
            lab = _lab(self.k, y[sl] if y is not None else None, len(x), dev)
            acc = 0
            for _ in range(n_mc):
                rec, kl = self._loss(x, lab)
                acc = acc + rec + kl
            out.append((acc / n_mc).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def encode(self, X):
        dev = device()
        self.net.eval()
        return np.concatenate([self.net.encode(torch.as_tensor(X[sl]).to(dev),
                                               _lab(self.k, None, len(X[sl]), dev))[0].cpu().numpy()
                               for sl in batches(len(X), 4096)])

    @torch.no_grad()
    def sample(self, n, y=None):
        dev = device()
        g = torch.Generator(device=dev).manual_seed(self.seed + 23)
        out = []
        for sl in batches(n, 4096):
            m = sl.stop - sl.start
            lab = _lab(self.k, np.asarray(y)[sl] if y is not None else None, m, dev)
            z = torch.randn(m, self.latent, device=dev, generator=g)
            mean = self.net.decode(z, lab)
            x = mean + torch.randn(mean.shape, device=dev, generator=g) * self.net.log_sigma.exp()
            out.append(x.cpu().numpy())
        return np.concatenate(out).astype(np.float32)


class Flow:
    """Neural spline flow (zuko NSF) with a one-hot class context; ported from genagent models/flow.py.
    Keeps the best checkpoint on training-internal held-out rows."""

    def __init__(self, d, n_classes=0, transforms=4, hidden=128, seed=0):
        import zuko

        self.k, self.seed = n_classes, seed
        self.flow = zuko.flows.NSF(d, context=n_classes, transforms=transforms,
                                   hidden_features=[hidden] * 2).to(device())

    def _ctx(self, y, dev):
        if not self.k or y is None:
            return None
        return F.one_hot(torch.as_tensor(np.asarray(y), device=dev), self.k).float()

    def _lp(self, x, y):
        c = self._ctx(y, x.device)
        return self.flow(c).log_prob(x) if c is not None else self.flow().log_prob(x)

    def fit(self, X, y=None, deadline=None, epochs=200, batch_size=256, lr=1e-3, X_hold=None, y_hold=None):
        dev = device()
        deadline = deadline or Deadline(None)
        Xt = torch.as_tensor(X)
        opt = torch.optim.Adam(self.flow.parameters(), lr=lr)
        best, best_state, ep, best_ep, self.val_curve = float("inf"), None, 0, 0, []
        for ep in range(1, epochs + 1):
            self.flow.train()
            perm = torch.randperm(len(Xt))
            for sl in batches(len(Xt), batch_size):
                idx = perm[sl]
                loss = -self._lp(Xt[idx].to(dev), y[idx.numpy()] if y is not None else None).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.flow.parameters(), 5.0)
                opt.step()
                if deadline.expired():
                    break
            if X_hold is not None and len(X_hold):
                v = float(-self.log_prob(X_hold, y_hold).mean())
                self.val_curve.append(v)
                if v < best:
                    best, best_ep = v, ep
                    best_state = {k: t.detach().clone() for k, t in self.flow.state_dict().items()}
                elif ep - best_ep >= PATIENCE:   # early stopping on the internal holdout
                    break
            if deadline.expired():
                break
        if best_state is not None:
            self.flow.load_state_dict(best_state)
        self.flow.eval()
        self.epochs_run, self.best_hold = ep, (best if math.isfinite(best) else None)
        return self

    @torch.no_grad()
    def log_prob(self, X, y=None):
        dev = device()
        self.flow.eval()
        return np.concatenate([self._lp(torch.as_tensor(X[sl]).to(dev), y[sl] if y is not None else None)
                               .cpu().numpy() for sl in batches(len(X), 4096)])

    @torch.no_grad()
    def sample(self, n, y=None):
        dev = device()
        torch.manual_seed(self.seed + 17)
        out = []
        for sl in batches(n, 4096):
            m = sl.stop - sl.start
            c = self._ctx(np.asarray(y)[sl] if y is not None else None, dev)
            E = self.flow(c).sample() if c is not None else self.flow().sample((m,))
            out.append(E.cpu().numpy().clip(-8, 8))   # guard against rare tail explosions
        return np.concatenate(out).astype(np.float32)


_SVGP_CLASS = None


def _svgp_class():
    """GPyTorch model: d independent sparse variational GPs (shared ARD-RBF kernel), built on first use."""
    global _SVGP_CLASS
    if _SVGP_CLASS is not None:
        return _SVGP_CLASS
    import gpytorch
    from gpytorch.models import ApproximateGP
    from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy

    class _SVGP(ApproximateGP):
        def __init__(self, Z: torch.Tensor, d: int):
            batch = torch.Size([d])
            q_u = CholeskyVariationalDistribution(len(Z), batch_shape=batch)
            strategy = VariationalStrategy(self, Z.unsqueeze(0).repeat(d, 1, 1), q_u, learn_inducing_locations=True)
            super().__init__(strategy)
            self.mean_module = gpytorch.means.ZeroMean()
            self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=Z.shape[1]))

        def forward(self, z):
            return gpytorch.distributions.MultivariateNormal(self.mean_module(z), self.covar_module(z))

    _SVGP_CLASS = _SVGP
    return _SVGP


class GPLVM:
    """Amortized Bayesian GPLVM (Titsias & Lawrence 2010, back-constrained by an MLP encoder) with
    GPyTorch; ported from genagent models/gplvm.py (vector case, no labels). Trained on at most
    `max_points` rows; encoding is amortized, so every row gets a latent."""

    def __init__(self, d, latent_dim=5, n_inducing=64, enc_width=256, seed=0):
        self.d, self.q, self.m, self.w, self.seed = d, int(min(latent_dim, d)), n_inducing, enc_width, seed

    def _posterior(self, Y):
        mu, s = self.enc(Y).chunk(2, -1)
        return mu, F.softplus(s) + 1e-4

    def fit(self, E, deadline=None, epochs=100, batch_size=256, lr=0.01):
        import gpytorch
        from sklearn.decomposition import PCA

        dev = device()
        deadline = deadline or Deadline(None)
        n = len(E)
        torch.manual_seed(self.seed)
        Y = torch.as_tensor(E, device=dev)
        # PCA scaled to the N(0, I) prior places the inducing points and warm-starts the encoder
        P = PCA(self.q, random_state=self.seed).fit_transform(E)
        P = torch.as_tensor(P / (P.std(0) + 1e-6), dtype=torch.float32, device=dev)
        self.enc = MLP(self.d, 2 * self.q, [self.w, self.w], layernorm=True).to(dev)
        self._warm_start(Y, P)
        Z = P[torch.randperm(n, device=dev)[:min(self.m, n)]].clone()
        self.gp = _svgp_class()(Z.cpu(), self.d).to(dev)
        self.lik = gpytorch.likelihoods.GaussianLikelihood(batch_shape=torch.Size([self.d])).to(dev)
        mll = gpytorch.mlls.VariationalELBO(self.lik, self.gp, num_data=n)
        opt = torch.optim.Adam(list(self.gp.parameters()) + list(self.lik.parameters()) + list(self.enc.parameters()),
                               lr=lr)
        self.gp.train(), self.lik.train(), self.enc.train()
        ep, self.curve = 0, []
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for sl in batches(n, batch_size):
                Yb = Y[perm[sl]]
                mu, s = self._posterior(Yb)
                z = mu + s * torch.randn_like(s)
                # Per-point ELBO: outputs' expected log-lik minus inducing KL / n, plus the latent KL once per point
                kl_z = (0.5 * (mu ** 2 + s ** 2 - 1) - torch.log(s)).sum(1).mean()
                loss = -mll(self.gp(z), Yb.T).sum() + kl_z
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(Yb)
                if deadline.expired():
                    break
            self.curve.append(tot / n)
            if deadline.expired():
                break
        self.gp.eval(), self.lik.eval(), self.enc.eval()
        self.epochs_run = ep
        return self

    def _warm_start(self, Y, P, steps: int = 300):
        """Regress the encoder mean onto the principal components (spread-out PCA-like start)."""
        opt = torch.optim.Adam(self.enc.parameters(), lr=1e-3)
        g = torch.Generator(device=Y.device).manual_seed(self.seed)
        for _ in range(steps):
            idx = torch.randint(0, len(Y), (min(256, len(Y)),), device=Y.device, generator=g)
            loss = F.mse_loss(self._posterior(Y[idx])[0], P[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def encode(self, E):
        Y = torch.as_tensor(E, device=device())
        return np.concatenate([self._posterior(Y[sl])[0].cpu().numpy() for sl in batches(len(Y), 4096)])


class VecGAN:
    """Conditional WGAN-GP with MLP generator / layer-norm critic and one-hot labels; ported from
    genagent models/gan.py (vector branch; no output activation, since embeddings are unbounded)."""

    def __init__(self, d, n_classes=0, z_dim=64, width=256, n_critic=5, gp_lambda=10.0, seed=0):
        dev = device()
        self.d, self.k, self.z, self.nc, self.gp, self.seed = d, n_classes, z_dim, n_critic, gp_lambda, seed
        self.G = MLP(z_dim + n_classes, d, [width // 2, width]).to(dev)
        self.D = MLP(d + n_classes, 1, [width, width // 2], layernorm=True).to(dev)

    def _oh(self, y, n, dev):
        if not self.k or y is None:
            return torch.zeros(n, self.k, device=dev)
        return F.one_hot(torch.as_tensor(np.asarray(y), device=dev), self.k).float()

    def fit(self, X, y=None, deadline=None, epochs=300, batch_size=128, lr=1e-4):
        dev = device()
        deadline = deadline or Deadline(None)
        Xt = torch.as_tensor(X)
        og = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.9))
        od = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.9))
        ep = 0
        for ep in range(1, epochs + 1):
            perm = torch.randperm(len(Xt))
            for i, sl in enumerate(batches(len(Xt), batch_size)):
                idx = perm[sl]
                real = Xt[idx].to(dev)
                oh = self._oh(y[idx.numpy()] if y is not None else None, len(idx), dev)
                fake = self.G(torch.cat([torch.randn(len(idx), self.z, device=dev), oh], 1))
                ld = self.D(torch.cat([fake.detach(), oh], 1)).mean() - self.D(torch.cat([real, oh], 1)).mean()
                # Gradient penalty on interpolates
                eps = torch.rand(len(real), 1, device=dev)
                inter = (eps * real + (1 - eps) * fake.detach()).requires_grad_(True)
                gr = torch.autograd.grad(self.D(torch.cat([inter, oh], 1)).sum(), inter, create_graph=True)[0]
                ld = ld + self.gp * ((gr.norm(dim=1) - 1) ** 2).mean()
                od.zero_grad()
                ld.backward()
                od.step()
                if i % self.nc == 0:   # one generator step per n_critic critic steps
                    lg = -self.D(torch.cat([fake, oh], 1)).mean()
                    og.zero_grad()
                    lg.backward()
                    og.step()
                if deadline.expired():
                    break
            if deadline.expired():
                break
        self.G.eval()
        self.epochs_run = ep
        return self

    @torch.no_grad()
    def sample(self, n, y=None):
        dev = device()
        g = torch.Generator(device=dev).manual_seed(self.seed + 13)
        out = []
        for sl in batches(n, 4096):
            m = sl.stop - sl.start
            oh = self._oh(np.asarray(y)[sl] if y is not None else None, m, dev)
            out.append(self.G(torch.cat([torch.randn(m, self.z, device=dev, generator=g), oh], 1)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def _ema_update(ema, net, decay, step):
    decay = min(decay, (1 + step) / (10 + step))   # warm-up so short runs are not dominated by the init
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), net.parameters()):
            pe.lerp_(p, 1 - decay)


class VecDDPM:
    """Class-conditional DDPM (epsilon prediction, classifier-free label dropout, EMA, cosine LR) with a
    residual MLP denoiser; ported from genagent models/ddpm.py (vector branch). Ancestral sampling."""

    def __init__(self, d, n_classes=0, width=256, depth=4, p_uncond=0.1, ema_decay=0.999, seed=0):
        from diffusers import DDPMScheduler

        self.d, self.k, self.p_uncond, self.ema_decay, self.seed = d, n_classes, p_uncond, ema_decay, seed
        self.net = MLPDenoiser(d, n_classes + 1, width, depth).to(device())
        # Standardized vectors are unbounded: the scheduler must not clip to [-1, 1]
        self.sched = DDPMScheduler(num_train_timesteps=1000, clip_sample=False)

    def fit(self, X, y=None, deadline=None, steps=3000, batch_size=256, lr=1e-3):
        dev = device()
        deadline = deadline or Deadline(None)
        Xt = torch.as_tensor(X, device=dev)
        lab_all = _lab(self.k, y, len(Xt), dev)
        g = torch.Generator(device=dev).manual_seed(self.seed)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr)
        lr_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        ema = copy.deepcopy(self.net).eval()
        T = self.sched.config.num_train_timesteps
        step = 0
        for step in range(1, steps + 1):
            idx = torch.randint(0, len(Xt), (batch_size,), device=dev, generator=g)
            x0, lab = Xt[idx], lab_all[idx]
            drop = torch.rand(len(lab), device=dev) < self.p_uncond
            lab = torch.where(drop, torch.full_like(lab, self.k), lab)
            noise = torch.randn_like(x0)
            t = torch.randint(0, T, (len(x0),), device=dev)
            loss = F.mse_loss(self.net(self.sched.add_noise(x0, noise, t), t, lab), noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
            lr_s.step()
            _ema_update(ema, self.net, self.ema_decay, step)
            if deadline.expired():
                break
        self.net, self.steps_run = ema, step
        return self

    @torch.no_grad()
    def sample(self, n, y=None, sampling_steps: int = 1000):
        from diffusers import DDPMScheduler

        dev = device()
        sched = DDPMScheduler.from_config(self.sched.config)
        sched.set_timesteps(sampling_steps)
        gen = torch.Generator(device=dev).manual_seed(self.seed + 19)
        out = []
        for sl in batches(n, 4096):
            m = sl.stop - sl.start
            lab = _lab(self.k, np.asarray(y)[sl] if y is not None else None, m, dev)
            x = torch.randn((m, self.d), device=dev, generator=gen)
            for t in sched.timesteps:
                tt = torch.full((m,), int(t), device=dev, dtype=torch.long)
                x = sched.step(self.net(x, tt, lab), t, x, generator=gen).prev_sample
            out.append(x.cpu().numpy().clip(-8, 8))
        return np.concatenate(out).astype(np.float32)


class CTGANGen:
    """CTGAN / TVAE from the `ctgan` library on embedding columns; ported from genagent models/tabular.py.
    CTGAN conditions on the label column (training-by-sampling, log_frequency); TVAE has no label input,
    so the generation tools fit one TVAE per target class."""

    LABEL = "__label__"

    def __init__(self, kind: str, d: int, n_classes=0, seed=0):
        self.kind, self.d, self.k, self.seed = kind, d, n_classes, seed
        self.cols = [f"e{j}" for j in range(d)]

    def fit(self, X, y=None, deadline=None, epochs=300, batch_size=500):
        from ctgan import CTGAN, TVAE
        from ctgan.synthesizers import ctgan as ctgan_mod, tvae as tvae_mod

        deadline = deadline or Deadline(None)
        df = pd.DataFrame(X, columns=self.cols)
        discrete = []
        if y is not None and self.k and self.kind == "ctgan":
            df[self.LABEL] = np.asarray(y).astype(str)
            discrete = [self.LABEL]
        n = len(df)
        if self.kind == "ctgan":
            bs = max(10, (min(batch_size, n) // 10) * 10)   # must be divisible by pac = 10
            self.model, mod = CTGAN(epochs=epochs, batch_size=bs, log_frequency=True), ctgan_mod
        else:
            self.model, mod = TVAE(epochs=epochs, batch_size=max(2, min(batch_size, n))), tvae_mod
        self.model.set_random_state(self.seed)
        with _deadline_epochs(mod, deadline):
            self.model.fit(df, discrete_columns=discrete)
        self.has_label = bool(discrete)
        return self

    def sample(self, n, y=None):
        if y is None or not self.has_label:
            return self.model.sample(n)[self.cols].to_numpy(np.float32)
        y = np.asarray(y)
        out = np.empty((n, self.d), np.float32)
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            s = self.model.sample(len(idx), condition_column=self.LABEL, condition_value=str(c))
            out[idx] = s[self.cols].to_numpy(np.float32)[:len(idx)]
        return out


# ===================================================================== generator factory

class _Generator:
    """Uniform fit/sample wrapper over the generators: standardizes with training statistics and maps
    samples back. `per_class` models (TVAE) are fitted separately for each requested class."""

    def __init__(self, name: str, epochs: int, seed: int):
        if name not in GENERATORS:
            raise ToolError(f"unknown generator {name!r}; choose from {list(GENERATORS)}")
        self.name, self.epochs, self.seed = name, int(epochs or 0), seed
        self.per_class = name == "tvae"

    def _one(self, d, k):
        n = self.name
        if n == "ppca":
            return PPCA(min(10, d - 1), self.seed)
        if n == "cvae":
            return CVAE(d, k, latent_dim=min(16, d), width=256, seed=self.seed)
        if n == "flow":
            if d > FLOW_MAX_DIM:
                raise ToolError(f"flow generator supports <= {FLOW_MAX_DIM} dimensions; reduce the embedding first")
            return Flow(d, k, seed=self.seed)
        if n == "gan":
            return VecGAN(d, k, seed=self.seed)
        if n == "ddpm":
            return VecDDPM(d, k, seed=self.seed)
        return CTGANGen(n, d, k, self.seed)

    def _fit_one(self, m, X, y, k, deadline):
        e = self.epochs
        rng = np.random.default_rng(self.seed)
        if isinstance(m, PPCA):
            return m.fit(X, y, k)
        if isinstance(m, (CVAE, Flow)):
            fi, ho = _holdout(len(X), rng)
            return m.fit(X[fi], y[fi] if y is not None else None, deadline, epochs=e or 200,
                         X_hold=X[ho], y_hold=y[ho] if y is not None else None)
        if isinstance(m, VecGAN):
            return m.fit(X, y, deadline, epochs=e or 300)
        if isinstance(m, VecDDPM):
            steps = 3000 if not e else max(200, e * math.ceil(len(X) / 256))
            return m.fit(X, y, deadline, steps=steps)
        return m.fit(X, y, deadline, epochs=e or 300)

    def fit(self, E: np.ndarray, y: np.ndarray | None, n_classes: int, deadline: Deadline,
            classes: list[int] | None = None):
        seed_everything(self.seed)
        self.scaler = _Scaler(E)
        X = self.scaler.fwd(E)
        d = X.shape[1]
        if self.per_class and y is not None:
            self.models = {}
            for c in classes if classes is not None else range(n_classes):
                self.models[c] = self._fit_one(self._one(d, 0), X[y == c], None, 0, deadline)
        else:
            self.model = self._fit_one(self._one(d, n_classes if y is not None else 0), X, y, n_classes, deadline)
        return self

    def sample(self, n: int, c: int | None = None) -> np.ndarray:
        if self.per_class and c is not None:
            Z = self.models[c].sample(n)
        else:
            Z = self.model.sample(n, None if c is None else np.full(n, c))
        return self.scaler.inv(Z)


# ===================================================================== fidelity metrics (from genagent metrics.py)

def _sub(A, n, rng):
    return A if len(A) <= n else A[rng.choice(len(A), n, replace=False)]


def mmd_rbf(a: np.ndarray, b: np.ndarray, bandwidth: float | None = None) -> float:
    """Unbiased squared MMD with an RBF kernel (median-heuristic bandwidth on the pooled sample)."""
    from sklearn.metrics import pairwise_distances

    ab = np.concatenate([a, b]).astype(np.float64)
    d2 = pairwise_distances(ab, metric="sqeuclidean")
    if bandwidth is None:
        bandwidth = np.sqrt(np.median(d2[d2 > 0]) / 2)
    K = np.exp(-d2 / (2 * bandwidth ** 2))
    n, m = len(a), len(b)
    if n < 2 or m < 2:
        return float("nan")
    kxx = (K[:n, :n].sum() - np.trace(K[:n, :n])) / (n * (n - 1))
    kyy = (K[n:, n:].sum() - np.trace(K[n:, n:])) / (m * (m - 1))
    return float(kxx + kyy - 2 * K[:n, n:].mean())


def c2st_auc(real: np.ndarray, fake: np.ndarray, seed: int = 0) -> float:
    """Classifier two-sample test: cross-validated AUROC of real vs synthetic (0.5 = indistinguishable).
    Classes are balanced by subsampling the larger side."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    rng = np.random.default_rng(seed)
    m = min(len(real), len(fake), 3000)
    if m < 5:
        return float("nan")
    real, fake = _sub(real, m, rng), _sub(fake, m, rng)
    X = np.concatenate([real, fake])
    y = np.r_[np.zeros(m), np.ones(m)]
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(min(5, m), shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def prdc(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict:
    """k-NN precision / recall / density / coverage (Naeem et al. 2020)."""
    from sklearn.metrics import pairwise_distances
    from sklearn.neighbors import NearestNeighbors

    r_rad = NearestNeighbors(n_neighbors=k + 1).fit(real).kneighbors(real)[0][:, -1]
    f_rad = NearestNeighbors(n_neighbors=k + 1).fit(fake).kneighbors(fake)[0][:, -1]
    d_fr = pairwise_distances(fake, real)
    inside = d_fr < r_rad[None, :]
    return {"precision": float(inside.any(1).mean()), "recall": float((d_fr.T < f_rad[None, :]).any(1).mean()),
            "density": float(inside.sum(1).mean() / k), "coverage": float((d_fr.min(0) < r_rad).mean())}


def _auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def _r4(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (float, np.floating)):
            out[k] = None if not np.isfinite(v) else round(float(v), 4)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


# ===================================================================== atypicality scoring (shared)

def _inject(X, frac: float, rng: np.random.Generator):
    """Stress-test samples: each injected row takes every feature from an independently chosen real row,
    so marginals are kept but the joint structure is broken (off-manifold combinations)."""
    n, p = X.shape
    m = max(5, int(round(frac * n)))
    rows = rng.integers(0, n, size=(m, p))
    if sp.issparse(X):
        Xd = X.toarray()
        return sp.csr_matrix(Xd[rows, np.arange(p)[None, :]])
    return np.asarray(X)[rows, np.arange(p)[None, :]]


def _score_result(ctx: ToolContext, method: str, src: Artifact, scores: np.ndarray, inj: np.ndarray,
                  eval_idx: np.ndarray, eval_name: str, qc: Artifact | None, extra: dict,
                  notes: list[str]) -> ToolResult:
    """Common outputs of the atypicality scorers: scores artifact, stress-test and QC metrics, histogram."""
    scores = np.asarray(scores, np.float64)
    tr = ctx.train_idx
    metrics = {"stress_auroc": _auroc(scores[eval_idx], inj), "stress_n_injected": int(len(inj)),
               "train_vs_heldout_auroc": _auroc(scores[tr], scores[eval_idx]),
               "score_median_train": float(np.median(scores[tr])),
               "score_median_heldout": float(np.median(scores[eval_idx]))}
    if qc is not None:
        from scipy.stats import spearmanr

        q = np.asarray(qc.data, np.float64)
        ok = np.isfinite(q) & np.isfinite(scores)
        metrics["qc_spearman"] = float(spearmanr(scores[ok], q[ok])[0]) if ok.sum() > 3 else float("nan")
    metrics.update(extra)
    notes = list(notes) + [
        f"stress test: {len(inj)} synthetic off-manifold samples (feature-wise permuted {eval_name} rows) were "
        f"scored against the real {eval_name} samples; stress_auroc measures sensitivity to broken feature "
        "dependence only, not to real biological rarity"]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    allv = np.r_[scores, inj]
    lo, hi = np.quantile(allv, [0.005, 0.995])
    bins = np.linspace(lo, hi if hi > lo else lo + 1, 60)
    ax.hist(np.clip(scores[tr], lo, hi), bins, density=True, alpha=0.45, label="train")
    ax.hist(np.clip(scores[eval_idx], lo, hi), bins, density=True, alpha=0.45, label=f"{eval_name} (real)")
    ax.hist(np.clip(inj, lo, hi), bins, density=True, histtype="step", lw=2, color="crimson",
            label="injected (stress test)")
    ax.set_xlabel(f"{method} atypicality score (higher = more atypical)")
    ax.set_ylabel("density")
    ax.set_title(f"{method}: stress AUROC {metrics['stress_auroc']:.3f}")
    ax.legend(fontsize=8)
    p = ctx.figure("score_hist")
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    art = Artifact("scores", scores.astype(np.float32),
                   _src_meta(src, method, direction="higher = more atypical"))
    return ToolResult(outputs={"scores": art}, metrics=_r4(metrics), figures=[ctx.rel(p)], notes=notes)


def _prep_scorer(ctx: ToolContext, inputs: dict, standardize: bool = True, max_dim: int = MAX_DIM):
    """Embedding, its (optionally standardized) version, held-out rows and injected stress samples."""
    seed_everything(ctx.seed)
    E = _embedding(inputs, max_dim=max_dim)
    sc = _Scaler(E[ctx.train_idx]) if standardize else None
    X = sc.fwd(E) if sc else E
    ev, ev_name = _eval_rows(ctx)
    return E, X, ev, ev_name


# ===================================================================== encoders

@tool("ppca_encode")
def ppca_encode(ctx: ToolContext, inputs: dict, n_components: int = 10, **_) -> ToolResult:
    E = _embedding(inputs)
    tr = ctx.train_idx
    m = PPCA(n_components, ctx.seed).fit(E[tr])
    Z = m.encode(E)
    return ToolResult(outputs={"embedding": Artifact("embedding", Z, _src_meta(inputs["embedding"], "ppca"))},
                      metrics=_r4({"n_components": m.q, "explained_variance_ratio": m.explained,
                                   "noise_variance": m.sigma2}))


@tool("cvae_encode")
def cvae_encode(ctx: ToolContext, inputs: dict, latent_dim: int = 10, epochs: int = 200, width: int = 128,
                beta: float = 1.0, **_) -> ToolResult:
    seed_everything(ctx.seed)
    E = _embedding(inputs)
    tr = ctx.train_idx
    sc = _Scaler(E[tr])
    X = sc.fwd(E)
    fi, ho = _holdout(len(tr), np.random.default_rng(ctx.seed))
    m = CVAE(X.shape[1], 0, latent_dim, width, beta=beta, seed=ctx.seed)
    m.fit(X[tr[fi]], None, ctx.deadline, epochs=epochs, X_hold=X[tr[ho]])
    Z = m.encode(X)
    torch.cuda.empty_cache()
    # Active units: latent dimensions whose posterior mean varies across samples (others collapsed to the prior)
    active = int((Z[tr].var(0) > 0.01).sum())
    notes = ["cvae_encode stopped at the deadline"] if ctx.deadline.expired() else []
    return ToolResult(outputs={"embedding": Artifact("embedding", Z, _src_meta(inputs["embedding"], "vae"))},
                      metrics=_r4({"epochs_run": m.epochs_run, "best_holdout_neg_elbo": m.best_hold,
                                   "active_latent_dims": active, "latent_dim": latent_dim}), notes=notes)


@tool("gplvm_encode")
def gplvm_encode(ctx: ToolContext, inputs: dict, latent_dim: int = 5, n_inducing: int = 64, epochs: int = 100,
                 max_points: int = 5000, **_) -> ToolResult:
    seed_everything(ctx.seed)
    E = _embedding(inputs, max_dim=512)
    tr = ctx.train_idx
    if max_points > 20000:
        raise ToolError("gplvm_encode: max_points above 20000 is too slow; the encoder is amortized, so a "
                        "subsample suffices")
    sc = _Scaler(E[tr])
    X = sc.fwd(E)
    rng = np.random.default_rng(ctx.seed)
    sub = tr if len(tr) <= max_points else np.sort(rng.choice(tr, max_points, replace=False))
    m = GPLVM(X.shape[1], latent_dim, n_inducing, seed=ctx.seed).fit(X[sub], ctx.deadline, epochs=epochs)
    Z = m.encode(X)
    torch.cuda.empty_cache()
    notes = [f"GPLVM trained on {len(sub)} of {len(tr)} training samples (amortized encoder applied to all)"] \
        if len(sub) < len(tr) else []
    return ToolResult(outputs={"embedding": Artifact("embedding", Z, _src_meta(inputs["embedding"], "gplvm"))},
                      metrics=_r4({"epochs_run": m.epochs_run, "points_used": int(len(sub)),
                                   "final_neg_elbo_per_point": m.curve[-1] if m.curve else float("nan"),
                                   "latent_dim": m.q}), notes=notes)


# ===================================================================== atypicality scorers (embedding)

@tool("ppca_score")
def ppca_score(ctx: ToolContext, inputs: dict, n_components: int = 10, stress_frac: float = 0.05, **_) -> ToolResult:
    E, X, ev, evn = _prep_scorer(ctx, inputs, standardize=True)
    m = PPCA(n_components, ctx.seed).fit(X[ctx.train_idx])
    inj = _inject(X[ev], stress_frac, np.random.default_rng(ctx.seed + 1))
    return _score_result(ctx, "ppca", inputs["embedding"], -m.log_likelihood(X), -m.log_likelihood(inj), ev, evn,
                         inputs.get("qc"), {"n_components": m.q, "explained_variance_ratio": m.explained},
                         ["PPCA is Gaussian: it sees only means and covariances, so on decorrelated inputs (e.g. PCA "
                          "coordinates) permuted stress samples look typical by construction and stress_auroc stays "
                          "near 0.5"])


@tool("flow_score")
def flow_score(ctx: ToolContext, inputs: dict, epochs: int = 200, transforms: int = 4, hidden: int = 128,
               stress_frac: float = 0.05, **_) -> ToolResult:
    E, X, ev, evn = _prep_scorer(ctx, inputs, standardize=True, max_dim=FLOW_MAX_DIM)
    tr = ctx.train_idx
    fi, ho = _holdout(len(tr), np.random.default_rng(ctx.seed))
    m = Flow(X.shape[1], 0, transforms, hidden, seed=ctx.seed)
    m.fit(X[tr[fi]], None, ctx.deadline, epochs=epochs, X_hold=X[tr[ho]])
    inj = _inject(X[ev], stress_frac, np.random.default_rng(ctx.seed + 1))
    s, s_inj = -m.log_prob(X), -m.log_prob(inj)
    torch.cuda.empty_cache()
    notes = ["flow_score stopped at the deadline"] if ctx.deadline.expired() else []
    return _score_result(ctx, "flow", inputs["embedding"], s, s_inj, ev, evn, inputs.get("qc"),
                         {"epochs_run": m.epochs_run, "best_holdout_nll": m.best_hold}, notes)


@tool("vae_score")
def vae_score(ctx: ToolContext, inputs: dict, latent_dim: int = 10, epochs: int = 200, width: int = 128,
              stress_frac: float = 0.05, **_) -> ToolResult:
    E, X, ev, evn = _prep_scorer(ctx, inputs, standardize=True)
    tr = ctx.train_idx
    fi, ho = _holdout(len(tr), np.random.default_rng(ctx.seed))
    m = CVAE(X.shape[1], 0, latent_dim, width, seed=ctx.seed)
    m.fit(X[tr[fi]], None, ctx.deadline, epochs=epochs, X_hold=X[tr[ho]])
    inj = _inject(X[ev], stress_frac, np.random.default_rng(ctx.seed + 1))
    s, s_inj = m.neg_elbo(X), m.neg_elbo(inj)
    torch.cuda.empty_cache()
    notes = ["vae_score stopped at the deadline"] if ctx.deadline.expired() else []
    return _score_result(ctx, "vae", inputs["embedding"], s, s_inj, ev, evn, inputs.get("qc"),
                         {"epochs_run": m.epochs_run, "best_holdout_neg_elbo": m.best_hold}, notes)


@tool("knn_score")
def knn_score(ctx: ToolContext, inputs: dict, k: int = 10, standardize: bool = False, stress_frac: float = 0.05,
              **_) -> ToolResult:
    from sklearn.neighbors import NearestNeighbors

    E, X, ev, evn = _prep_scorer(ctx, inputs, standardize=standardize)
    tr = ctx.train_idx
    k = int(min(k, len(tr) - 1))
    nn_ = NearestNeighbors(n_neighbors=k + 1).fit(X[tr])
    d, _ = nn_.kneighbors(X)
    s = d[:, :k].mean(1)
    # A training sample's nearest neighbour is itself: use its next k neighbours instead
    dtr, _ = nn_.kneighbors(X[tr])
    s[tr] = dtr[:, 1:].mean(1)
    inj = _inject(X[ev], stress_frac, np.random.default_rng(ctx.seed + 1))
    s_inj = nn_.kneighbors(inj, n_neighbors=k)[0].mean(1)
    return _score_result(ctx, "knn", inputs["embedding"], s, s_inj, ev, evn, inputs.get("qc"), {"k": k},
                         ["kNN distance scores depend on the embedding's scale and on local density: samples of "
                          "small populations score high even when they are typical members of that population"])


# ===================================================================== scVI / scANVI on counts

def _quiet_scvi(seed: int):
    import scvi

    scvi.settings.seed = seed
    scvi.settings.dl_num_workers = 0
    scvi.settings.verbosity = logging.WARNING
    for name in ("lightning", "lightning.pytorch", "pytorch_lightning", "scvi"):
        logging.getLogger(name).setLevel(logging.ERROR)
    return scvi


def _adata(X: sp.csr_matrix, labels: np.ndarray | None = None):
    import anndata as ad

    a = ad.AnnData(sp.csr_matrix(X, dtype=np.float32))
    a.obs_names = [f"c{i}" for i in range(X.shape[0])]
    if labels is not None:
        a.obs["label"] = pd.Categorical(np.asarray(labels).astype(str))
    return a


def _train_kw(deadline: Deadline, frac: float = 1.0) -> dict:
    """Lightning wall-clock cap from the step deadline."""
    rem = deadline.remaining()
    if not math.isfinite(rem):
        return {}
    return {"max_time": datetime.timedelta(seconds=max(10.0, rem * frac))}


def _fit_scvi(ctx: ToolContext, Xtr: sp.csr_matrix, n_latent, n_hidden, n_layers, max_epochs, batch_size, lr,
              labels=None, frac: float = 1.0):
    """scVI (scvi-tools) on counts, 10% of the given cells held out for early stopping; ported from
    genagent models/scrna.py (SCVIModel._fit_scvi)."""
    scvi = _quiet_scvi(ctx.seed)
    a = _adata(Xtr, labels)
    scvi.model.SCVI.setup_anndata(a, labels_key="label" if labels is not None else None)
    model = scvi.model.SCVI(a, n_latent=n_latent, n_hidden=n_hidden, n_layers=n_layers, gene_likelihood="nb")
    model.train(max_epochs=max_epochs, batch_size=batch_size, plan_kwargs={"lr": lr}, enable_progress_bar=False,
                train_size=0.9, early_stopping=True, early_stopping_patience=20, **_train_kw(ctx.deadline, frac))
    return model


def _hist_last(model, key: str):
    h = model.history
    return float(h[key].values.ravel()[-1]) if key in h and len(h[key]) else float("nan")


@torch.no_grad()
def _scvi_recon_nll(model, X: sp.csr_matrix, Z: np.ndarray, per_count: bool = False) -> np.ndarray:
    """Per-cell negative log-likelihood of the observed counts under the NB decoder at the posterior
    mean latent and the observed library size (genagent SCVIModel.anomaly_score)."""
    mod = model.module
    dev = mod.device
    out = []
    for sl in batches(X.shape[0], 1024):
        x = torch.as_tensor(X[sl].toarray(), device=dev)
        lib = x.sum(1, keepdim=True).clamp(min=1)
        z = torch.as_tensor(Z[sl], dtype=torch.float32, device=dev)
        px = mod.generative(z=z, library=torch.log(lib), batch_index=torch.zeros(len(z), 1, device=dev))["px"]
        nll = -px.log_prob(x).sum(-1)
        out.append((nll / lib.squeeze(1) if per_count else nll).cpu().numpy())
    return np.concatenate(out)


def _scvi_common(ctx, inputs, n_hvg, n_latent, max_epochs, stress_frac, per_count):
    """Fit scVI on training cells' HVG counts; latent and recon NLL for all cells and stress samples."""
    seed_everything(ctx.seed)
    X, genes = _rna_counts(ctx, inputs["counts"], n_hvg)
    tr = ctx.train_idx
    model = _fit_scvi(ctx, X[tr], n_latent, 128, 1, max_epochs, 128, 1e-3)
    Z = model.get_latent_representation(_adata(X), give_mean=True).astype(np.float32)
    s = _scvi_recon_nll(model, X, Z, per_count)
    ev, evn = _eval_rows(ctx)
    inj = _inject(X[ev], stress_frac, np.random.default_rng(ctx.seed + 1))
    Zi = model.get_latent_representation(_adata(inj), give_mean=True)
    s_inj = _scvi_recon_nll(model, inj, Zi, per_count)
    lib = np.asarray(X.sum(1)).ravel()
    from scipy.stats import spearmanr

    info = {"n_hvg": int(len(genes)), "epochs_run": int(len(model.history["elbo_train"])),
            "elbo_validation_final": _hist_last(model, "elbo_validation"),
            "recon_nll_library_spearman": float(spearmanr(s, lib)[0])}
    notes = [f"scVI trained on {len(tr)} training cells x {len(genes)} HVGs (selected on training cells)"]
    if ctx.deadline.expired():
        notes.append("scVI training stopped at the deadline")
    rho = info["recon_nll_library_spearman"]
    if abs(rho) > 0.5:
        # PBMC check: raw NLL rho = +0.85 with library size, per-count NLL rho = -0.76; neither is depth-neutral
        notes.append(f"the reconstruction NLL score is confounded with library size (Spearman {rho:+.2f}"
                     f"{', per count' if per_count else ''}); read top-ranked cells together with QC metrics")
    del model
    torch.cuda.empty_cache()
    return Z, s, s_inj, ev, evn, info, notes


@tool("scvi_encode")
def scvi_encode(ctx: ToolContext, inputs: dict, n_hvg: int = 2000, n_latent: int = 10, max_epochs: int = 200,
                per_count: bool = False, **_) -> ToolResult:
    Z, s, _, _, _, info, notes = _scvi_common(ctx, inputs, n_hvg, n_latent, max_epochs, 0.05, per_count)
    meta = _src_meta(inputs["counts"], "scvi", n_hvg=info["n_hvg"])
    return ToolResult(outputs={"embedding": Artifact("embedding", Z, meta),
                               "scores": Artifact("scores", s.astype(np.float32),
                                                  {**meta, "direction": "higher = more atypical",
                                                   "score": "reconstruction NLL"})},
                      metrics=_r4({**info, "n_latent": n_latent}), notes=notes)


@tool("scvi_score")
def scvi_score(ctx: ToolContext, inputs: dict, n_hvg: int = 2000, n_latent: int = 10, max_epochs: int = 200,
               per_count: bool = False, stress_frac: float = 0.05, **_) -> ToolResult:
    Z, s, s_inj, ev, evn, info, notes = _scvi_common(ctx, inputs, n_hvg, n_latent, max_epochs, stress_frac, per_count)
    return _score_result(ctx, "scvi", inputs["counts"], s, s_inj, ev, evn, inputs.get("qc"), info, notes)


@tool("scanvi_transfer")
def scanvi_transfer(ctx: ToolContext, inputs: dict, n_hvg: int = 2000, n_latent: int = 10, max_epochs: int = 200,
                    scanvi_epochs: int = 50, **_) -> ToolResult:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    seed_everything(ctx.seed)
    y = ctx.labels()
    if y is None:
        raise ToolError("scanvi_transfer needs reference labels (dataset label column)")
    X, genes = _rna_counts(ctx, inputs["counts"], n_hvg)
    tr, va, te = ctx.train_idx, ctx.val_idx, ctx.test_idx
    # Only training labels are visible; validation / test cells enter unlabeled (semi-supervised, transductive)
    lab = np.full(len(y), UNLABELED, dtype=object)
    lab[tr] = y[tr]
    scvi = _quiet_scvi(ctx.seed)
    model = _fit_scvi(ctx, X, n_latent, 128, 1, max_epochs, 128, 1e-3, labels=lab, frac=0.6)
    sc_model = scvi.model.SCANVI.from_scvi_model(model, unlabeled_category=UNLABELED)
    # Short KL warm-up (genagent: a long default warm-up leaves q(z2) off the prior in short runs)
    sc_model.train(max_epochs=scanvi_epochs, batch_size=128, train_size=0.9, enable_progress_bar=False,
                   plan_kwargs={"lr": 1e-3, "n_epochs_kl_warmup": max(1, scanvi_epochs // 5)},
                   **_train_kw(ctx.deadline))
    pred = np.asarray(sc_model.predict(), dtype=str)
    Z = sc_model.get_latent_representation().astype(np.float32)
    del model, sc_model
    torch.cuda.empty_cache()
    m = {"n_hvg": int(len(genes)), "n_classes_train": int(len(np.unique(y[tr]))),
         "train_accuracy": accuracy_score(y[tr], pred[tr])}
    for nm, idx in (("val", va), ("test", te)):
        if len(idx):
            m[f"{nm}_accuracy"] = accuracy_score(y[idx], pred[idx])
            m[f"{nm}_macro_f1"] = f1_score(y[idx], pred[idx], average="macro", zero_division=0)
    figs = []
    ev = te if len(te) else va
    if len(ev):
        classes = np.unique(np.r_[y[ev], pred[ev]])
        cm = confusion_matrix(y[ev], pred[ev], labels=classes).astype(float)
        cm /= np.maximum(cm.sum(1, keepdims=True), 1)
        plt = _plt()
        sz = max(4.0, 0.35 * len(classes) + 2)
        fig, ax = plt.subplots(figsize=(sz, sz))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
        ax.set_yticks(range(len(classes)), classes, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("reference")
        ax.set_title(f"scANVI label transfer ({'test' if len(te) else 'val'}, row-normalized)")
        p = ctx.figure("confusion")
        fig.savefig(p, dpi=120, bbox_inches="tight")
        plt.close(fig)
        figs.append(ctx.rel(p))
    notes = ["scANVI saw only training labels; validation and test cells were included unlabeled during training "
             "(transductive, no label leakage)"]
    meta = _src_meta(inputs["counts"], "scanvi")
    return ToolResult(outputs={"labels": Artifact("labels", pred, {**meta, "kind": "predicted"}),
                               "embedding": Artifact("embedding", Z, meta)},
                      metrics=_r4(m), figures=figs, notes=notes)


# ===================================================================== generation experiments

@tool("augment_ablation")
def augment_ablation(ctx: ToolContext, inputs: dict, generator: str = "cvae", minority_frac: float = 0.05,
                     target_classes: str = "", max_synthetic_per_real: float = 5.0, n_per_class: int = 0,
                     n_seeds: int = 3, epochs: int = 0, **_) -> ToolResult:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score

    E = _embedding(inputs)
    y = ctx.labels()
    if y is None:
        raise ToolError("augment_ablation needs reference labels")
    tr, va = ctx.train_idx, ctx.val_idx
    if len(va) < 10:
        raise ToolError("augment_ablation needs a validation split")
    classes, yi = np.unique(y[tr], return_inverse=True)
    counts = np.bincount(yi)
    if target_classes:
        want = [c.strip() for c in str(target_classes).split(",") if c.strip()]
        bad = [c for c in want if c not in classes]
        if bad:
            raise ToolError(f"target_classes {bad} not among training classes {list(classes)}")
        targets = [int(np.flatnonzero(classes == c)[0]) for c in want]
    else:
        targets = [c for c in range(len(classes)) if counts[c] / len(tr) < minority_frac]
    skipped = [classes[c] for c in targets if counts[c] < 3]
    targets = [c for c in targets if counts[c] >= 3]
    if not targets:
        raise ToolError(f"no training class below minority_frac={minority_frac} with >= 3 samples; raise "
                        "minority_frac or name target_classes")
    goal = max(np.median(counts), minority_frac * len(tr))
    if n_per_class:
        n_syn = {c: int(n_per_class) for c in targets}
    else:
        n_syn = {c: int(min(max(goal - counts[c], 0), max_synthetic_per_real * counts[c])) for c in targets}
    if sum(n_syn.values()) == 0:
        raise ToolError("target classes are already at the fill target; nothing to synthesize")

    sc = _Scaler(E[tr])
    Xtr, Xva = sc.fwd(E[tr]), sc.fwd(E[va])
    yva = y[va]

    def run_lr(X, yy, cw=None):
        clf = LogisticRegression(max_iter=2000, class_weight=cw).fit(X, yy)
        p = clf.predict(Xva)
        per = f1_score(yva, p, labels=classes, average=None, zero_division=0)
        return f1_score(yva, p, labels=classes, average="macro", zero_division=0), per

    present = np.isin(classes, yva)   # minority F1 only over target classes present in validation
    tmask = np.zeros(len(classes), bool)
    tmask[targets] = True
    tsel = tmask & present
    base_macro, base_per = run_lr(Xtr, y[tr])
    cw_macro, _ = run_lr(Xtr, y[tr], "balanced")
    deltas, mdeltas, per_aug, fid = [], [], [], {c: {"mmd": [], "c2st": []} for c in targets}
    ref_mmd = {}
    for c in targets:   # noise floor: real validation vs real training samples of the class
        rv = Xva[yva == classes[c]]
        if len(rv) >= 5:
            ref_mmd[c] = mmd_rbf(_sub(Xtr[yi == c], 1000, np.random.default_rng(0)), rv)
    notes = []
    for s in range(int(n_seeds)):
        rem = ctx.deadline.remaining()
        dl = Deadline(rem / (n_seeds - s) if math.isfinite(rem) else None)
        if s > 0 and ctx.deadline.expired():
            notes.append(f"deadline reached after {s} of {n_seeds} seeds")
            break
        g = _Generator(generator, epochs, ctx.seed + 1000 * s).fit(E[tr], yi, len(classes), dl, classes=targets)
        parts, labs = [], []
        for c in targets:
            if n_syn[c] == 0:
                continue
            S = sc.fwd(g.sample(n_syn[c], c))
            parts.append(S)
            labs.append(np.full(n_syn[c], classes[c], dtype=object))
            rng = np.random.default_rng(ctx.seed + s)
            fid[c]["mmd"].append(mmd_rbf(_sub(S, 1000, rng), _sub(Xtr[yi == c], 1000, rng)))
            fid[c]["c2st"].append(c2st_auc(Xtr[yi == c], S, seed=ctx.seed + s))
        torch.cuda.empty_cache()
        aug_macro, aug_per = run_lr(np.concatenate([Xtr] + parts), np.concatenate([y[tr]] + labs))
        deltas.append(aug_macro - base_macro)
        mdeltas.append(aug_per[tsel].mean() - base_per[tsel].mean() if tsel.any() else float("nan"))
        per_aug.append(aug_per)
    if not per_aug:
        raise ToolError("augment_ablation ran out of time before the first seed finished")
    per_aug = np.mean(per_aug, 0)
    rows = [{"class": classes[c], "n_train_real": int(counts[c]), "n_synthetic": n_syn[c],
             "val_f1_real": round(float(base_per[c]), 4), "val_f1_augmented": round(float(per_aug[c]), 4),
             "synthetic_mmd": round(float(np.nanmean(fid[c]["mmd"])), 4) if fid[c]["mmd"] else None,
             "real_mmd_reference": round(float(ref_mmd[c]), 4) if c in ref_mmd else None,
             "c2st_auroc": round(float(np.nanmean(fid[c]["c2st"])), 4) if fid[c]["c2st"] else None,
             "in_validation": bool(present[c])} for c in targets]
    table = pd.DataFrame(rows)
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0  # noqa: E731
    metrics = {"val_macro_f1_real": base_macro, "val_macro_f1_augmented_mean": base_macro + float(np.mean(deltas)),
               "delta_macro_f1_mean": float(np.mean(deltas)), "delta_macro_f1_sd": sd(deltas),
               "val_minority_f1_real": float(base_per[tsel].mean()) if tsel.any() else float("nan"),
               "delta_minority_f1_mean": float(np.nanmean(mdeltas)), "delta_minority_f1_sd": sd(mdeltas),
               "val_macro_f1_class_weighted": cw_macro,
               "synthetic_mmd_mean": float(np.nanmean([np.nanmean(fid[c]["mmd"]) for c in targets if fid[c]["mmd"]])),
               "real_mmd_reference_mean": float(np.mean(list(ref_mmd.values()))) if ref_mmd else float("nan"),
               "synthetic_c2st_auroc_mean": float(np.nanmean([np.nanmean(fid[c]["c2st"]) for c in targets
                                                              if fid[c]["c2st"]])),
               "n_target_classes": len(targets), "n_synthetic_per_seed": int(sum(n_syn.values())),
               "seeds_completed": len(deltas)}
    if skipped:
        notes.append(f"classes with < 3 training samples skipped: {skipped}")
    notes.append(f"augmentation ablation with generator '{generator}' fitted on training rows only; logistic "
                 "regression evaluated on the validation split; the class-weighted arm is a non-generative reference")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(max(5.0, 0.6 * len(targets) + 2), 3.6))
    xs = np.arange(len(targets))
    ax.bar(xs - 0.2, [base_per[c] for c in targets], 0.4, label="real only")
    ax.bar(xs + 0.2, [per_aug[c] for c in targets], 0.4, label=f"real + {generator} synthetic")
    ax.set_xticks(xs, [str(classes[c]) for c in targets], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("validation F1")
    ax.set_title(f"augmentation ablation: macro-F1 delta {metrics['delta_macro_f1_mean']:+.3f}")
    ax.legend(fontsize=8)
    p = ctx.figure("augment_f1")
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return ToolResult(outputs={"table": Artifact("table", table, {"description": "per target class augmentation "
                                                                                 "results and synthetic fidelity"})},
                      metrics=_r4(metrics), figures=[ctx.rel(p)], tables={"augmentation": rows}, notes=notes)


@tool("synthesize")
def synthesize(ctx: ToolContext, inputs: dict, generator: str = "cvae", n: int = 0, epochs: int = 0, **_) -> ToolResult:
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    E = _embedding(inputs)
    tr = ctx.train_idx
    ref, ref_name = _eval_rows(ctx)
    n = int(n) if n else len(tr)
    g = _Generator(generator, epochs, ctx.seed).fit(E[tr], None, 0, ctx.deadline)
    S = g.sample(n)
    torch.cuda.empty_cache()
    out_dir = ctx.run_path / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{ctx.step_id}_synthetic.npy"
    np.save(path, S)
    # All fidelity metrics in the training-standardized space, against held-out real samples
    sc = _Scaler(E[tr])
    Xs, Xr, Xt = sc.fwd(S), sc.fwd(E[ref]), sc.fwd(E[tr])
    rng = np.random.default_rng(ctx.seed)
    m = min(2000, len(Xr))
    Rr, Ss, Tt = _sub(Xr, m, rng), _sub(Xs, m, rng), _sub(Xt, m, rng)
    metrics = {"mmd": mmd_rbf(Ss, Rr), "mmd_real_reference": mmd_rbf(Tt, Rr), "c2st_auroc": c2st_auc(Rr, Ss, ctx.seed)}
    metrics.update(prdc(Rr, Ss))
    # Memorization check: distance of synthetic vs held-out samples to their closest training sample
    nn_ = NearestNeighbors(n_neighbors=1).fit(Xt)
    d_s, d_h = nn_.kneighbors(Ss)[0][:, 0], nn_.kneighbors(Rr)[0][:, 0]
    metrics["dcr_ratio"] = float(np.median(d_s) / max(np.median(d_h), 1e-12))
    metrics["n_synthetic"] = n
    pca = PCA(2, random_state=ctx.seed).fit(Xt)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    a, b = pca.transform(Rr), pca.transform(Ss)
    ax.scatter(a[:, 0], a[:, 1], s=4, alpha=0.5, label=f"real ({ref_name})")
    ax.scatter(b[:, 0], b[:, 1], s=4, alpha=0.5, label=f"synthetic ({generator})")
    ax.set_xlabel("PC1 (train)")
    ax.set_ylabel("PC2 (train)")
    ax.set_title(f"{generator}: MMD {metrics['mmd']:.4f} (real ref {metrics['mmd_real_reference']:.4f})")
    ax.legend(fontsize=8, markerscale=3)
    p = ctx.figure("pca_overlay")
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    rows = [{"comparison": f"synthetic vs real {ref_name}", **_r4({k: metrics[k] for k in
                                                                  ("mmd", "c2st_auroc", "precision", "recall",
                                                                   "density", "coverage")})},
            {"comparison": f"real train vs real {ref_name} (reference)", "mmd": round(metrics["mmd_real_reference"], 4)}]
    notes = [f"{n} unconditional samples from '{generator}' fitted on training rows, saved to {ctx.rel(path)}; "
             f"fidelity measured against held-out {ref_name} samples in the training-standardized embedding"]
    if ctx.deadline.expired():
        notes.append("generator training stopped at the deadline")
    return ToolResult(outputs={"table": Artifact("table", pd.DataFrame(rows), {"description": "synthesis fidelity"})},
                      metrics=_r4(metrics), figures=[ctx.rel(p)],
                      tables={"fidelity": rows, "synthetic_samples": {"path": ctx.rel(path), "shape": list(S.shape)}},
                      notes=notes)


# ===================================================================== smoke cases

def _smoke_embedding(ds, ctx):
    X = np.asarray(ds.modalities["m1"].X, np.float32)
    tr = ds.idx("train")
    return Artifact("embedding", (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6), {"modality": "m1", "method": "scaled"})


def _smoke_counts(ds, ctx):
    from ..invoke import data_artifact

    return {"counts": data_artifact(ds, "rna")}


def _emb_case(params):
    return {"data": "synthetic", "build": lambda ds, ctx: ({"embedding": _smoke_embedding(ds, ctx)}, dict(params))}


SMOKE = {
    "ppca_encode": _emb_case({"n_components": 5}),
    "cvae_encode": _emb_case({"epochs": 5}),
    "gplvm_encode": _emb_case({"epochs": 3}),
    "ppca_score": _emb_case({}),
    "flow_score": _emb_case({"epochs": 5}),
    "vae_score": _emb_case({"epochs": 5}),
    "knn_score": _emb_case({}),
    "augment_ablation": _emb_case({"generator": "ppca", "target_classes": "c0", "n_per_class": 50, "n_seeds": 2}),
    "synthesize": _emb_case({"generator": "cvae", "epochs": 5}),
    "scvi_encode": {"data": "pbmc", "build": lambda ds, ctx: (_smoke_counts(ds, ctx), {"n_hvg": 500, "max_epochs": 5})},
    "scvi_score": {"data": "pbmc", "build": lambda ds, ctx: (_smoke_counts(ds, ctx), {"n_hvg": 500, "max_epochs": 5})},
    "scanvi_transfer": {"data": "pbmc", "build": lambda ds, ctx: (_smoke_counts(ds, ctx),
                                                                 {"n_hvg": 500, "max_epochs": 5, "scanvi_epochs": 3})},
}
