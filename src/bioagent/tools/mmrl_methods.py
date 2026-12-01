"""Representation-learning family (heritage: mmrl): single-input stage methods and two-input fusions.

Single input (`embedding` or dense `matrix`) -> `embedding`:
- self-supervised MLP encoders on vector data (simclr, moco, byol, simsiam, mae), label-free;
- supervised dimension reduction (pls, sir, save, spca, nca), fitted on training labels only;
- contrastive dimension reduction (cpca, pcpca, clvm), needing a foreground/background group column;
- graph autoencoders (gcn, gat) on a kNN graph of all samples (transductive, label-free).

Two inputs (`a`, `b`, row-aligned views of the same samples) -> `paired_embedding` (aligned views)
and `embedding` (fused = mean of the aligned views): dcca, clip_fusion, vicreg_fusion, barlow_fusion
(two-tower MLPs) and mvae_fusion (product-of-experts VAE with Gaussian likelihoods).

Neural methods standardise their inputs with training-row statistics (option `standardize`), train
on training rows with early stopping on the validation rows, stop at `ctx.deadline`, and report
`final_train_loss`, `final_val_loss`, `epochs_run`, `seconds`, `stopped_by_budget`.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import Artifact, ToolContext, ToolError, ToolResult, tool
from ..utils import Deadline, device, seed_everything

MAX_DENSE_CELLS = 5e7        # n x p above which a sparse input is not densified
MAX_NEURAL_FEATURES = 5000   # wider inputs: reduce first (GPU memory, conditioning)


# ================================================================ input / output helpers

def _x(a: Artifact, op: str, max_features: int | None = MAX_NEURAL_FEATURES) -> np.ndarray:
    """Dense float32 rows of an embedding / matrix artifact, with size guards."""
    if a.type == "paired_embedding":
        raise ToolError(f"{op} takes one embedding; fuse the paired views first")
    X = a.data
    if sp.issparse(X):
        if X.shape[0] * X.shape[1] > MAX_DENSE_CELLS:
            raise ToolError(f"{op}: sparse input {X.shape} is too large to densify; reduce features first "
                            "(PCA/LSI embedding or highly variable features)")
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    if max_features is not None and X.shape[1] > max_features:
        raise ToolError(f"{op}: {X.shape[1]} features; reduce to <= {max_features} first (e.g. a PCA embedding)")
    if not np.isfinite(X).all():
        raise ToolError(f"{op}: input contains NaN/inf; impute or filter first")
    return X


def _standardize(X: np.ndarray, tr: np.ndarray) -> np.ndarray:
    return (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)


def _emb(Z: np.ndarray, method: str, src: Artifact, **meta) -> Artifact:
    m = {"method": method, "modality": src.meta.get("modality"), "source_method": src.meta.get("method"), **meta}
    return Artifact("embedding", np.ascontiguousarray(Z, dtype=np.float32), m)


def _hist_metrics(h: dict) -> dict:
    return {"final_train_loss": round(h["train_loss"][-1], 4) if h["train_loss"] else None,
            "final_val_loss": round(h["val_loss"][-1], 4) if h["val_loss"] else None,
            "epochs_run": int(h["epochs_run"]), "seconds": round(float(h["seconds"]), 4),
            "stopped_by_budget": bool(h["stopped_by_budget"]), "early_stopped": bool(h.get("early_stopped", False))}


def _budget_note(h: dict, method: str) -> list[str]:
    return [f"{method} stopped at the time budget after {h['epochs_run']} epochs; the representation may be "
            "under-trained."] if h["stopped_by_budget"] else []


def _cleanup():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ================================================================ shared networks, losses, loop
# ported from mmrl methods/base.py (mlp, augment, info_nce, vicreg, barlow, dcca_loss, train_loop, embed_all)

def mlp(d_in: int, hidden: int, d_out: int, depth: int = 2, dropout: float = 0.1, bn: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = d_in
    for _ in range(depth - 1):
        layers += [nn.Linear(d, hidden)] + ([nn.BatchNorm1d(hidden)] if bn else []) + [nn.GELU(), nn.Dropout(dropout)]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def augment(x: torch.Tensor, mask: float = 0.3, noise: float = 0.1) -> torch.Tensor:
    """Vector-data augmentation for self-supervised views: random feature masking + Gaussian noise."""
    keep = (torch.rand_like(x) > mask).float()
    return x * keep + noise * torch.randn_like(x) * x.std(0, keepdim=True).clamp_min(1e-3)


def info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric InfoNCE (CLIP loss) between paired rows of a and b."""
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a @ b.T / temperature
    t = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t))


def vicreg(a: torch.Tensor, b: torch.Tensor, inv=25.0, var=25.0, cov=1.0) -> torch.Tensor:
    """VICReg (Bardes et al. 2022): invariance (MSE) + variance hinge + covariance decorrelation."""
    def var_term(z):
        return F.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean()

    def cov_term(z):
        z = z - z.mean(0)
        c = (z.T @ z) / (len(z) - 1)
        off = c - torch.diag(torch.diag(c))
        return (off ** 2).sum() / z.shape[1]

    return inv * F.mse_loss(a, b) + var * (var_term(a) + var_term(b)) + cov * (cov_term(a) + cov_term(b))


def barlow(a: torch.Tensor, b: torch.Tensor, lam: float = 5e-3) -> torch.Tensor:
    """Barlow Twins (Zbontar et al. 2021): cross-correlation of standardized embeddings -> identity."""
    a = (a - a.mean(0)) / (a.std(0) + 1e-5)
    b = (b - b.mean(0)) / (b.std(0) + 1e-5)
    c = a.T @ b / len(a)
    on = ((torch.diagonal(c) - 1) ** 2).sum()
    off = (c ** 2).sum() - (torch.diagonal(c) ** 2).sum()
    return on + lam * off


def dcca_loss(a: torch.Tensor, b: torch.Tensor, reg: float = 1e-3) -> torch.Tensor:
    """Deep CCA (Andrew et al. 2013): minus the sum of canonical correlations, i.e. the nuclear norm of
    T = S11^{-1/2} S12 S22^{-1/2} computed on the minibatch."""
    n, d = a.shape
    a, b = a - a.mean(0), b - b.mean(0)
    s11 = a.T @ a / (n - 1) + reg * torch.eye(d, device=a.device)
    s22 = b.T @ b / (n - 1) + reg * torch.eye(d, device=a.device)
    s12 = a.T @ b / (n - 1)

    def inv_sqrt(s):
        w, v = torch.linalg.eigh(s)
        return v @ torch.diag(w.clamp_min(reg).rsqrt()) @ v.T

    t = inv_sqrt(s11) @ s12 @ inv_sqrt(s22)
    return -torch.linalg.svdvals(t).sum()


def train_loop(params, step: Callable[[np.ndarray], torch.Tensor], n_train: int, epochs: int, batch_size: int,
               lr: float, deadline: Deadline, seed: int, val_fn: Callable[[], float] | None = None,
               weight_decay: float = 1e-4, patience: int = 10, on_epoch: Callable | None = None) -> dict:
    """Minibatch AdamW + cosine schedule; `step(batch_positions)` returns the loss. Early stopping on
    `val_fn` (lower is better); stops at the deadline. Returns a history dict."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)
    hist: dict[str, Any] = {"train_loss": [], "val_loss": [], "epochs_run": 0, "stopped_by_budget": False,
                            "early_stopped": False}
    best, bad, t0 = math.inf, 0, time.time()
    bs = min(batch_size, n_train)
    for ep in range(epochs):
        perm = rng.permutation(n_train)
        tot, nb = 0.0, 0
        for i in range(0, n_train - bs + 1, bs):  # drop the last partial batch (batch statistics need size)
            loss = step(perm[i:i + bs])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
            if deadline.expired():
                break
        sched.step()
        hist["train_loss"].append(tot / max(nb, 1))
        hist["epochs_run"] = ep + 1
        if on_epoch:
            on_epoch(ep)
        if val_fn is not None:
            v = float(val_fn())
            hist["val_loss"].append(v)
            if v < best - 1e-4:
                best, bad = v, 0
            else:
                bad += 1
                if bad >= patience:
                    hist["early_stopped"] = True
                    break
        if deadline.expired():
            hist["stopped_by_budget"] = True
            break
    hist["seconds"] = round(time.time() - t0, 1)
    return hist


def to_t(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device())


@torch.no_grad()
def embed_all(net: nn.Module, X: np.ndarray, bs: int = 2048) -> np.ndarray:
    net.eval()
    return np.concatenate([net(to_t(X[i:i + bs])).float().cpu().numpy() for i in range(0, len(X), bs)])


# ================================================================ self-supervised (mmrl methods/ssl.py)

def _ssl_setup(X, ctx, d, hidden, depth):
    seed_everything(ctx.seed)
    if len(ctx.train_idx) < 16:
        raise ToolError("self-supervised training needs at least 16 training rows")
    enc = mlp(X.shape[1], hidden, d, depth).to(device())
    Xv = to_t(X[ctx.val_idx]) if len(ctx.val_idx) >= 8 else None
    return enc, to_t(X[ctx.train_idx]), Xv


def _ssl_run(X, ctx, loss_fn, nets, enc, Xt, Xv, epochs, batch_size, lr, on_epoch=None):
    params = [p for n in nets for p in n.parameters() if p.requires_grad]

    def step(b):
        for n in nets:
            n.train()
        return loss_fn(Xt[b])

    def val():
        for n in nets:
            n.eval()
        with torch.no_grad():
            torch.manual_seed(0)       # same augmentations every epoch: comparable validation losses
            return float(loss_fn(Xv[:2048]))

    hist = train_loop(params, step, len(Xt), epochs, batch_size, lr, ctx.deadline, ctx.seed,
                      val if Xv is not None else None, on_epoch=on_epoch)
    Z = embed_all(enc, X)
    return Z, hist


def _ssl_tool(method: str, body):
    """Wrap an SSL body(X, ctx, **params) -> (Z, hist) as a tool with standard I/O and metrics."""
    def fn(ctx: ToolContext, inputs: dict, standardize: bool = True, **params) -> ToolResult:
        E = inputs["embedding"]
        X = _x(E, method)
        if standardize:
            X = _standardize(X, ctx.train_idx)
        try:
            Z, hist = body(X, ctx, **params)
        finally:
            _cleanup()
        return ToolResult(outputs={"embedding": _emb(Z, method, E)}, metrics=_hist_metrics(hist),
                          notes=_budget_note(hist, method))
    return fn


def _simclr(X, ctx, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.3, noise=0.1,
            temperature=0.2, **_):
    enc, Xt, Xv = _ssl_setup(X, ctx, d, hidden, depth)
    head = mlp(d, hidden, 64, 2).to(device())

    def loss(x):
        return info_nce(head(enc(augment(x, mask, noise))), head(enc(augment(x, mask, noise))), temperature)

    return _ssl_run(X, ctx, loss, [enc, head], enc, Xt, Xv, epochs, batch_size, lr)


def _moco(X, ctx, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.3, noise=0.1,
          temperature=0.2, queue=4096, momentum=0.99, **_):
    enc, Xt, Xv = _ssl_setup(X, ctx, d, hidden, depth)
    head = mlp(d, hidden, 64, 2).to(device())
    k_enc, k_head = copy.deepcopy(enc), copy.deepcopy(head)
    for p in list(k_enc.parameters()) + list(k_head.parameters()):
        p.requires_grad = False
    state = {"queue": F.normalize(torch.randn(queue, 64, device=device()), dim=-1), "ptr": 0}

    def loss(x):
        q = F.normalize(head(enc(augment(x, mask, noise))), dim=-1)
        with torch.no_grad():
            if enc.training:      # momentum update of the key encoder
                for a, b in zip(list(enc.parameters()) + list(head.parameters()),
                                list(k_enc.parameters()) + list(k_head.parameters())):
                    b.mul_(momentum).add_(a.detach(), alpha=1 - momentum)
            k_enc.train(enc.training)
            k_head.train(enc.training)
            k = F.normalize(k_head(k_enc(augment(x, mask, noise))), dim=-1)
        logits = torch.cat([(q * k).sum(1, keepdim=True), q @ state["queue"].clone().T], 1) / temperature
        out = F.cross_entropy(logits, torch.zeros(len(q), dtype=torch.long, device=q.device))
        if enc.training:          # enqueue the newest keys, dequeue the oldest
            i, n = state["ptr"], len(k)
            idx = (torch.arange(n, device=k.device) + i) % queue
            state["queue"][idx] = k
            state["ptr"] = (i + n) % queue
        return out

    return _ssl_run(X, ctx, loss, [enc, head], enc, Xt, Xv, epochs, batch_size, lr)


def _byol_like(X, ctx, d, hidden, depth, epochs, batch_size, lr, mask, noise, momentum, use_target):
    enc, Xt, Xv = _ssl_setup(X, ctx, d, hidden, depth)
    proj = mlp(d, hidden, 64, 2).to(device())
    pred = mlp(64, hidden, 64, 2).to(device())
    tgt_enc, tgt_proj = copy.deepcopy(enc), copy.deepcopy(proj)
    for p in list(tgt_enc.parameters()) + list(tgt_proj.parameters()):
        p.requires_grad = False

    def neg_cos(p, z):
        return -(F.normalize(p, dim=-1) * F.normalize(z.detach(), dim=-1)).sum(-1).mean()

    def loss(x):
        v1, v2 = augment(x, mask, noise), augment(x, mask, noise)
        p1, p2 = pred(proj(enc(v1))), pred(proj(enc(v2)))
        if use_target:   # BYOL: targets from the momentum (EMA) network
            with torch.no_grad():
                tgt_enc.train(enc.training)
                tgt_proj.train(enc.training)
                z1, z2 = tgt_proj(tgt_enc(v1)), tgt_proj(tgt_enc(v2))
        else:            # SimSiam: targets from the same network with stop-gradient
            z1, z2 = proj(enc(v1)), proj(enc(v2))
        return 0.5 * (neg_cos(p1, z2) + neg_cos(p2, z1))

    def ema(_):
        if use_target:
            with torch.no_grad():
                for a, b in zip(list(enc.parameters()) + list(proj.parameters()),
                                list(tgt_enc.parameters()) + list(tgt_proj.parameters())):
                    b.mul_(momentum).add_(a.detach(), alpha=1 - momentum)

    return _ssl_run(X, ctx, loss, [enc, proj, pred], enc, Xt, Xv, epochs, batch_size, lr, on_epoch=ema)


def _byol(X, ctx, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.3, noise=0.1,
          momentum=0.99, **_):
    return _byol_like(X, ctx, d, hidden, depth, epochs, batch_size, lr, mask, noise, momentum, True)


def _simsiam(X, ctx, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.3, noise=0.1, **_):
    return _byol_like(X, ctx, d, hidden, depth, epochs, batch_size, lr, mask, noise, 0.0, False)


def _mae(X, ctx, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.5, **_):
    enc, Xt, Xv = _ssl_setup(X, ctx, d, hidden, depth)
    dec = mlp(d, hidden, X.shape[1], depth).to(device())

    def loss(x):   # reconstruct the masked features only
        m = (torch.rand_like(x) < mask).float()
        rec = dec(enc(x * (1 - m)))
        return (((rec - x) ** 2) * m).sum() / m.sum().clamp_min(1)

    return _ssl_run(X, ctx, loss, [enc, dec], enc, Xt, Xv, epochs, batch_size, lr)


# ported from mmrl methods/ssl.py::simclr
tool("simclr")(_ssl_tool("simclr", _simclr))
# ported from mmrl methods/ssl.py::moco
tool("moco")(_ssl_tool("moco", _moco))
# ported from mmrl methods/ssl.py::byol
tool("byol")(_ssl_tool("byol", _byol))
# ported from mmrl methods/ssl.py::simsiam
tool("simsiam")(_ssl_tool("simsiam", _simsiam))
# ported from mmrl methods/ssl.py::mae
tool("mae")(_ssl_tool("mae", _mae))


# ================================================================ supervised DR (mmrl methods/linear.py)

def _train_labels(ctx: ToolContext, op: str) -> tuple[np.ndarray, np.ndarray]:
    """Training rows with an assigned label, and their labels (never the val/test labels)."""
    lab = ctx.labels()
    if lab is None:
        raise ToolError(f"{op} needs a reference label column (supervised); choose a label-free method")
    tr = ctx.train_idx
    y = np.asarray(lab)[tr].astype(str)
    ok = (y != "") & (y != "nan")
    tr, y = tr[ok], y[ok]
    if len(np.unique(y)) < 2:
        raise ToolError(f"{op} needs at least two label classes among the training rows")
    return tr, y


def _pca_fit(X, tr, d, seed):
    from sklearn.decomposition import PCA

    d = int(min(d, X.shape[1], len(tr) - 1))
    p = PCA(d, random_state=seed).fit(X[tr])
    return p.transform(X), float(p.explained_variance_ratio_.sum())


def _whiten(X, tr, max_dim=50, seed=0):
    """Standardized coordinates z = S^{-1/2}(x - mu); wide inputs are first reduced to `max_dim`
    principal components (training rows) so S is well conditioned."""
    X = X.astype(np.float64)
    Xc = X - X[tr].mean(0)
    if X.shape[1] > max_dim:
        _, _, vt = np.linalg.svd(Xc[tr], full_matrices=False)
        Xc = Xc @ vt[:max_dim].T
    S = np.cov(Xc[tr].T) + 1e-6 * np.eye(Xc.shape[1])
    w, v = np.linalg.eigh(S)
    return Xc @ (v @ np.diag(w ** -0.5) @ v.T)


def _sup_result(Z, method, E, tr, notes=None, **metrics) -> ToolResult:
    return ToolResult(outputs={"embedding": _emb(Z, method, E, supervised=True)},
                      metrics={"n_train_labelled": int(len(tr)), "d": int(Z.shape[1]),
                               **{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in metrics.items()}},
                      notes=[f"{method} is supervised (fitted on training labels only); evaluate it on held-out "
                             "rows - training-row separation is optimistic."] + (notes or []))


# ported from mmrl methods/linear.py::pls
@tool("pls")
def pls_tool(ctx: ToolContext, inputs: dict, d: int = 10, **_) -> ToolResult:
    from sklearn.cross_decomposition import PLSRegression

    E = inputs["embedding"]
    X = _x(E, "pls", max_features=None)
    tr, y = _train_labels(ctx, "pls")
    classes = np.unique(y)
    Y = (y[:, None] == classes[None, :]).astype(float)          # one-hot training labels
    m = PLSRegression(n_components=int(min(d, X.shape[1], len(tr) - 1)), scale=False).fit(X[tr], Y)
    return _sup_result(m.transform(X), "pls", E, tr)


# ported from mmrl methods/linear.py::sir
@tool("sir")
def sir_tool(ctx: ToolContext, inputs: dict, d: int = 10, **_) -> ToolResult:
    E = inputs["embedding"]
    X = _x(E, "sir", max_features=None)
    tr, y = _train_labels(ctx, "sir")
    Z = _whiten(X, tr, seed=ctx.seed)
    Zt = Z[tr]
    # slices = classes: M = sum_h p_h zbar_h zbar_h'
    M = sum((y == c).mean() * np.outer(Zt[y == c].mean(0), Zt[y == c].mean(0)) for c in np.unique(y))
    w, v = np.linalg.eigh(M)
    d_used = int(min(d, len(np.unique(y)) - 1, Z.shape[1]))
    return _sup_result(Z @ v[:, np.argsort(-w)[:d_used]], "sir", E, tr,
                       notes=["SIR recovers at most (#classes - 1) directions."])


# ported from mmrl methods/linear.py::save
@tool("save")
def save_tool(ctx: ToolContext, inputs: dict, d: int = 10, **_) -> ToolResult:
    E = inputs["embedding"]
    X = _x(E, "save", max_features=None)
    tr, y = _train_labels(ctx, "save")
    Z = _whiten(X, tr, seed=ctx.seed)
    Zt = Z[tr]
    I = np.eye(Z.shape[1])
    M = np.zeros_like(I)
    # M = sum_h p_h (I - Cov_h)^2: directions where class covariances differ
    for c in np.unique(y):
        zc = Zt[y == c]
        if len(zc) < 3:
            continue
        D = I - np.cov(zc.T)
        M += (y == c).mean() * D @ D
    w, v = np.linalg.eigh(M)
    return _sup_result(Z @ v[:, np.argsort(-w)[:min(d, Z.shape[1])]], "save", E, tr)


# ported from mmrl methods/linear.py::spca
@tool("spca")
def spca_tool(ctx: ToolContext, inputs: dict, d: int = 10, n_features: int = 200, **_) -> ToolResult:
    from sklearn.feature_selection import f_classif

    E = inputs["embedding"]
    X = _x(E, "spca", max_features=None)
    tr, y = _train_labels(ctx, "spca")
    Fv, _ = f_classif(X[tr], y)
    keep = np.argsort(-np.nan_to_num(Fv))[:min(n_features, X.shape[1])]
    Z, evr = _pca_fit(X[:, keep], tr, d, ctx.seed)
    return _sup_result(Z, "spca", E, tr, n_features_kept=int(len(keep)), explained_variance_ratio_sum=evr)


# ported from mmrl methods/linear.py::nca
@tool("nca")
def nca_tool(ctx: ToolContext, inputs: dict, d: int = 10, max_train: int = 3000, pca_first: int = 50,
             **_) -> ToolResult:
    from sklearn.neighbors import NeighborhoodComponentsAnalysis

    E = inputs["embedding"]
    X = _x(E, "nca", max_features=None)
    tr, y = _train_labels(ctx, "nca")
    Xr = _pca_fit(X, tr, pca_first, ctx.seed)[0] if X.shape[1] > pca_first else X
    if len(tr) > max_train:
        sel = np.random.default_rng(ctx.seed).choice(len(tr), max_train, replace=False)
        tr, y = tr[sel], y[sel]
    m = NeighborhoodComponentsAnalysis(n_components=int(min(d, Xr.shape[1])), random_state=ctx.seed, max_iter=100)
    m.fit(Xr[tr], y)
    return _sup_result(m.transform(Xr), "nca", E, tr)


# ================================================================ contrastive DR (mmrl methods/linear.py)

def _fg_bg(ctx: ToolContext, op: str) -> tuple[np.ndarray, np.ndarray]:
    ds = ctx.ds
    if ds.group is None:
        raise ToolError(f"{op} needs a foreground/background group column (dataset fact 'groups')")
    g = ds.obs[ds.group].astype(str).to_numpy()[ctx.train_idx]
    fg, bg = ctx.train_idx[g == "foreground"], ctx.train_idx[g == "background"]
    if len(fg) < 3 or len(bg) < 3:
        raise ToolError(f"{op} needs foreground and background samples in the training split")
    return fg, bg


def _cdr_result(Z, method, E, fg, bg, **metrics) -> ToolResult:
    return ToolResult(outputs={"embedding": _emb(Z, method, E)},
                      metrics={"n_foreground": int(len(fg)), "n_background": int(len(bg)), "d": int(Z.shape[1]),
                               **metrics},
                      notes=[f"{method} keeps variation enriched in the foreground relative to the background; "
                             "structure shared by both groups is deliberately removed."])


# ported from mmrl methods/linear.py::cpca
@tool("cpca")
def cpca_tool(ctx: ToolContext, inputs: dict, d: int = 10, alpha: float = 1.0, **_) -> ToolResult:
    E = inputs["embedding"]
    X = _x(E, "cpca").astype(np.float64)
    fg, bg = _fg_bg(ctx, "cpca")
    mu_f, mu_b = X[fg].mean(0), X[bg].mean(0)
    cf, cb = np.atleast_2d(np.cov((X[fg] - mu_f).T)), np.atleast_2d(np.cov((X[bg] - mu_b).T))
    w, v = np.linalg.eigh(cf - alpha * cb)             # top eigenvectors of C_fg - alpha C_bg
    order = np.argsort(-w)[:d]
    return _cdr_result((X - mu_f) @ v[:, order], "cpca", E, fg, bg, top_eigenvalue=round(float(w[order[0]]), 4))


# ported from mmrl methods/linear.py::pcpca
@tool("pcpca")
def pcpca_tool(ctx: ToolContext, inputs: dict, d: int = 10, gamma: float = 0.5, **_) -> ToolResult:
    E = inputs["embedding"]
    X = _x(E, "pcpca").astype(np.float64)
    fg, bg = _fg_bg(ctx, "pcpca")
    mu = X[ctx.train_idx].mean(0)
    xf, xb = X[fg] - mu, X[bg] - mu
    n, m = len(fg), len(bg)
    if n - gamma * m <= 0:
        raise ToolError(f"pcpca needs n_fg - gamma*n_bg > 0 (n_fg={n}, n_bg={m}, gamma={gamma}); lower gamma")
    d = int(min(d, X.shape[1] - 1))
    C = (xf.T @ xf - gamma * xb.T @ xb) / (n - gamma * m)
    w, v = np.linalg.eigh(C)
    order = np.argsort(-w)
    w, v = w[order], v[:, order]
    s2 = max(float(w[d:].mean()), 1e-6)
    W = v[:, :d] * np.sqrt(np.clip(w[:d] - s2, 1e-8, None))    # closed-form ML loadings
    M = W.T @ W + s2 * np.eye(d)
    Z = (X - mu) @ W @ np.linalg.inv(M).T                       # posterior mean E[z|x] = M^{-1} W'(x - mu)
    return _cdr_result(Z, "pcpca", E, fg, bg, sigma2=round(s2, 4))


# ported from mmrl methods/linear.py::clvm
@tool("clvm")
def clvm_tool(ctx: ToolContext, inputs: dict, d_shared: int = 10, d_fg: int = 5, epochs: int = 300,
              lr: float = 0.05, **_) -> ToolResult:
    E = inputs["embedding"]
    X = _x(E, "clvm", max_features=1000)
    fg, bg = _fg_bg(ctx, "clvm")
    seed_everything(ctx.seed)
    t0 = time.time()
    p = X.shape[1]
    dev = device()
    xf, xb = to_t(X[fg]), to_t(X[bg])
    mf, mb = xf.mean(0), xb.mean(0)
    cf, cb = torch.cov((xf - mf).T), torch.cov((xb - mb).T)
    S = torch.nn.Parameter(0.1 * torch.randn(p, d_shared, device=dev))
    W = torch.nn.Parameter(0.1 * torch.randn(p, d_fg, device=dev))
    log_s2 = torch.nn.Parameter(torch.zeros((), device=dev))
    opt = torch.optim.Adam([S, W, log_s2], lr=lr)
    eye = torch.eye(p, device=dev)

    def nll(C, A):  # Gaussian negative log-likelihood per sample (up to constants)
        L = torch.linalg.cholesky(A)
        return 0.5 * (2 * torch.log(torch.diagonal(L)).sum() + torch.cholesky_solve(C, L).diagonal().sum())

    hist, stopped = [], False
    try:
        # fg ~ N(mu_x, SS' + WW' + s2 I), bg ~ N(mu_y, SS' + s2 I): exact marginal likelihood by gradient
        for _ep in range(epochs):
            s2 = log_s2.exp()
            loss = (nll(cf, S @ S.T + W @ W.T + s2 * eye) * len(fg) + nll(cb, S @ S.T + s2 * eye) * len(bg)) \
                / (len(fg) + len(bg))
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist.append(loss.item())
            if ctx.deadline.expired():
                stopped = True
                break
        with torch.no_grad():
            s2 = log_s2.exp()
            Lm = torch.cat([S, W], 1)                       # x = mu + [S W][z; t] + e
            M = Lm.T @ Lm + s2 * torch.eye(d_shared + d_fg, device=dev)
            post = torch.linalg.solve(M, Lm.T @ (to_t(X) - mf).T).T
            Z = post[:, d_shared:].cpu().numpy()          # foreground-specific factors t
    finally:
        _cleanup()
    res = _cdr_result(Z, "clvm", E, fg, bg, final_train_loss=round(hist[-1], 4), epochs_run=len(hist),
                      seconds=round(time.time() - t0, 4), stopped_by_budget=stopped, sigma2=round(float(s2), 4))
    return res


# ================================================================ graph autoencoders (mmrl methods/graph.py)

def _knn_edges(X: np.ndarray, k: int) -> np.ndarray:
    """Symmetrized kNN edge list (2 x E) without self loops."""
    from sklearn.neighbors import NearestNeighbors

    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    src = np.repeat(np.arange(len(X)), k)
    e = np.concatenate([np.stack([src, idx[:, 1:].ravel()]), np.stack([idx[:, 1:].ravel(), src])], 1)
    return np.unique(e, axis=1)


class GCNLayer(nn.Module):
    """H' = D^{-1/2}(A + I)D^{-1/2} H W (Kipf & Welling 2017)."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, h, adj):
        return torch.sparse.mm(adj, self.lin(h))


class GATLayer(nn.Module):
    """Multi-head graph attention (Velickovic et al. 2018) over an edge list (self loops included)."""

    def __init__(self, d_in, d_out, heads=4):
        super().__init__()
        assert d_out % heads == 0
        self.h, self.dh = heads, d_out // heads
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)

    def forward(self, h, edges):
        src, dst = edges
        n = h.shape[0]
        wh = self.lin(h).view(n, self.h, self.dh)
        e = F.leaky_relu((wh[src] * self.a_src).sum(-1) + (wh[dst] * self.a_dst).sum(-1), 0.2)  # E x heads
        # softmax over the incoming edges of each destination node
        emax = torch.full((n, self.h), -1e9, device=h.device).scatter_reduce(0, dst[:, None].expand_as(e), e, "amax")
        w = torch.exp(e - emax[dst])
        denom = torch.zeros(n, self.h, device=h.device).index_add_(0, dst, w)
        alpha = w / denom[dst].clamp_min(1e-12)
        out = torch.zeros(n, self.h, self.dh, device=h.device).index_add_(0, dst, alpha[..., None] * wh[src])
        return out.reshape(n, -1)


def _norm_adj(edges: np.ndarray, n: int) -> torch.Tensor:
    e = np.concatenate([edges, np.stack([np.arange(n), np.arange(n)])], 1)
    deg = np.bincount(e[0], minlength=n).astype(np.float32)
    val = 1 / np.sqrt(deg[e[0]] * deg[e[1]])
    return torch.sparse_coo_tensor(torch.as_tensor(e), torch.as_tensor(val), (n, n),
                                   check_invariants=True).coalesce().to(device())


def _graph_ae(ctx: ToolContext, inputs: dict, kind: str, d, hidden, k, epochs, lr, mask, standardize) -> ToolResult:
    E = inputs["embedding"]
    X = _x(E, kind)
    if standardize:
        X = _standardize(X, np.arange(len(X)))   # transductive: statistics of all rows
    n = len(X)
    if k >= n:
        raise ToolError(f"{kind}: k={k} must be smaller than the {n} samples")
    if kind == "gat" and hidden % 4:
        raise ToolError("gat: hidden must be divisible by 4 (attention heads)")
    seed_everything(ctx.seed)
    t0 = time.time()
    Xg = X
    if X.shape[1] > 50:   # kNN graph on 50 principal components of wide inputs
        from sklearn.decomposition import PCA

        Xg = PCA(50, random_state=ctx.seed).fit_transform(X)
    edges = _knn_edges(Xg, k)
    dev = device()
    try:
        x = to_t(X)
        if kind == "gcn":
            adj = _norm_adj(edges, n)
            l1, l2 = GCNLayer(X.shape[1], hidden).to(dev), GCNLayer(hidden, d).to(dev)
            enc = lambda h: l2(F.elu(l1(h, adj)), adj)  # noqa: E731
        else:
            et = torch.as_tensor(np.concatenate([edges, np.stack([np.arange(n), np.arange(n)])], 1), device=dev)
            l1, l2 = GATLayer(X.shape[1], hidden).to(dev), GATLayer(hidden, d, heads=1 if d % 4 else 4).to(dev)
            enc = lambda h: l2(F.elu(l1(h, et)), et)  # noqa: E731
        mods = [l1, l2]
        dec = nn.Sequential(nn.Linear(d, hidden), nn.ELU(), nn.Linear(hidden, X.shape[1])).to(dev)
        opt = torch.optim.Adam([p for m in mods + [dec] for p in m.parameters()], lr=lr, weight_decay=1e-5)
        pos = torch.as_tensor(edges, device=dev)
        rng = np.random.default_rng(ctx.seed)
        hist, stopped = [], False
        for _ep in range(epochs):
            # masked node-feature reconstruction + edge reconstruction with negative sampling
            m = (torch.rand(n, 1, device=dev) < mask).float()
            z = enc(x * (1 - m))
            rec = (((dec(z) - x) ** 2).mean(1) * m.squeeze(1)).sum() / m.sum().clamp_min(1)
            sel = torch.as_tensor(rng.choice(pos.shape[1], min(20000, pos.shape[1]), replace=False), device=dev)
            ps = pos[:, sel]
            neg = torch.randint(0, n, ps.shape, device=dev)
            zn = F.normalize(z, dim=-1)
            lp = F.binary_cross_entropy_with_logits(5 * (zn[ps[0]] * zn[ps[1]]).sum(-1),
                                                    torch.ones(ps.shape[1], device=dev))
            ln = F.binary_cross_entropy_with_logits(5 * (zn[neg[0]] * zn[neg[1]]).sum(-1),
                                                    torch.zeros(ps.shape[1], device=dev))
            loss = rec + lp + ln
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist.append(loss.item())
            if ctx.deadline.expired():
                stopped = True
                break
        with torch.no_grad():
            for mm in mods:
                mm.eval()
            Z = enc(x).cpu().numpy()
    finally:
        _cleanup()
    h = {"train_loss": hist, "val_loss": [], "epochs_run": len(hist), "seconds": time.time() - t0,
         "stopped_by_budget": stopped}
    return ToolResult(outputs={"embedding": _emb(Z, kind, E, graph=f"kNN k={k}", transductive=True)},
                      metrics={**_hist_metrics(h), "n_edges": int(edges.shape[1])},
                      notes=[f"{kind} is transductive: the kNN graph and training cover all samples (label-free)."]
                      + _budget_note(h, kind))


# ported from mmrl methods/graph.py::gcn
@tool("gcn")
def gcn_tool(ctx: ToolContext, inputs: dict, d: int = 32, hidden: int = 128, k: int = 15, epochs: int = 200,
             lr: float = 5e-3, mask: float = 0.3, standardize: bool = True, **_) -> ToolResult:
    return _graph_ae(ctx, inputs, "gcn", d, hidden, k, epochs, lr, mask, standardize)


# ported from mmrl methods/graph.py::gat
@tool("gat")
def gat_tool(ctx: ToolContext, inputs: dict, d: int = 32, hidden: int = 128, k: int = 15, epochs: int = 200,
             lr: float = 5e-3, mask: float = 0.3, standardize: bool = True, **_) -> ToolResult:
    return _graph_ae(ctx, inputs, "gat", d, hidden, k, epochs, lr, mask, standardize)


# ================================================================ fusion (mmrl methods/fusion.py)

def _pair_inputs(ctx: ToolContext, inputs: dict, op: str, standardize: bool):
    A, B = inputs["a"], inputs["b"]
    Xa, Xb = _x(A, op), _x(B, op)
    if len(Xa) != len(Xb) or len(Xa) != ctx.ds.n:
        raise ToolError(f"{op}: views a ({len(Xa)} rows) and b ({len(Xb)} rows) must both cover all {ctx.ds.n} "
                        "samples in dataset order")
    if len(ctx.train_idx) < 16:
        raise ToolError(f"{op} needs at least 16 training rows")
    if standardize:
        Xa, Xb = _standardize(Xa, ctx.train_idx), _standardize(Xb, ctx.train_idx)
    names = [A.meta.get("modality") or "a", B.meta.get("modality") or "b"]
    return A, B, Xa, Xb, names


def _fusion_outputs(method, a, b, fused, names, **meta) -> dict:
    m = {"method": method, "modalities": names, **meta}
    return {"paired_embedding": Artifact("paired_embedding", {"a": np.ascontiguousarray(a, dtype=np.float32),
                                                              "b": np.ascontiguousarray(b, dtype=np.float32)}, m),
            "embedding": Artifact("embedding", np.ascontiguousarray(fused, dtype=np.float32), dict(m))}


def _cca(A, B, tr, d, reg=1e-3):
    """Closed-form regularized CCA fitted on training rows; returns canonical variates of all rows and
    the training canonical correlations."""
    ma, mb = A[tr].mean(0), B[tr].mean(0)
    Ac, Bc = A - ma, B - mb
    n = len(tr)
    S11 = Ac[tr].T @ Ac[tr] / (n - 1) + reg * np.eye(A.shape[1])
    S22 = Bc[tr].T @ Bc[tr] / (n - 1) + reg * np.eye(B.shape[1])
    S12 = Ac[tr].T @ Bc[tr] / (n - 1)

    def inv_sqrt(S):
        w, v = np.linalg.eigh(S)
        return v @ np.diag(np.clip(w, 1e-10, None) ** -0.5) @ v.T

    i1, i2 = inv_sqrt(S11), inv_sqrt(S22)
    U, s, Vt = np.linalg.svd(i1 @ S12 @ i2)
    d = min(d, len(s))
    return Ac @ (i1 @ U[:, :d]), Bc @ (i2 @ Vt[:d].T), s[:d]


def _two_tower(ctx: ToolContext, inputs: dict, method: str, d=64, hidden=256, depth=2, epochs=100, batch_size=256,
               lr=1e-3, temperature=0.07, standardize=True, **_) -> ToolResult:
    A, B, Xa, Xb, names = _pair_inputs(ctx, inputs, method, standardize)
    seed_everything(ctx.seed)
    dev = device()
    try:
        towers = nn.ModuleDict({"a": mlp(Xa.shape[1], hidden, d, depth), "b": mlp(Xb.shape[1], hidden, d, depth)})
        towers = towers.to(dev)
        X = {"a": to_t(Xa), "b": to_t(Xb)}
        tr = torch.as_tensor(ctx.train_idx, device=dev)
        va = torch.as_tensor(ctx.val_idx, device=dev)

        def loss_on(rows):
            a, b = towers["a"](X["a"][rows]), towers["b"](X["b"][rows])
            if method == "clip_fusion":
                return info_nce(a, b, temperature)
            if method == "vicreg_fusion":
                return vicreg(a, b)
            if method == "barlow_fusion":
                return barlow(a, b)
            return dcca_loss(a, b)

        def step(bpos):
            towers.train()
            return loss_on(tr[torch.as_tensor(bpos, device=dev)])

        def val():
            towers.eval()
            with torch.no_grad():
                return float(loss_on(va[:max(batch_size, 2)]))

        hist = train_loop(list(towers.parameters()), step, len(tr), epochs, batch_size, lr, ctx.deadline, ctx.seed,
                          val if len(va) >= 8 else None)
        towers.eval()
        with torch.no_grad():
            outs = {k: torch.cat([towers[k](X[k][i:i + 4096]) for i in range(0, len(X[k]), 4096)]).cpu().numpy()
                    for k in ("a", "b")}
    finally:
        _cleanup()
    a, b = outs["a"].astype(np.float64), outs["b"].astype(np.float64)
    extra: dict[str, Any] = {}
    if method == "dcca":   # as in Andrew et al.: linear CCA on the trained towers' outputs gives the shared space
        a, b, s = _cca(a, b, ctx.train_idx, d=a.shape[1])
        extra["mean_canonical_corr_train"] = round(float(s.mean()), 4)
    elif method == "clip_fusion":
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
    # how well the views align on held-out pairs: mean cosine of matched validation rows
    if len(ctx.val_idx):
        an = a[ctx.val_idx] / (np.linalg.norm(a[ctx.val_idx], axis=1, keepdims=True) + 1e-12)
        bn = b[ctx.val_idx] / (np.linalg.norm(b[ctx.val_idx], axis=1, keepdims=True) + 1e-12)
        extra["val_pair_cosine"] = round(float((an * bn).sum(1).mean()), 4)
    return ToolResult(outputs=_fusion_outputs(method, a, b, (a + b) / 2, names),
                      metrics={**_hist_metrics(hist), **extra},
                      notes=[f"{method}: towers trained on training pairs (label-free); fused embedding = mean of the "
                             "aligned views."] + _budget_note(hist, method))


# ported from mmrl methods/fusion.py::two_tower (method dcca)
@tool("dcca")
def dcca_tool(ctx: ToolContext, inputs: dict, d: int = 20, hidden: int = 256, depth: int = 2, epochs: int = 100,
              batch_size: int = 512, lr: float = 1e-3, standardize: bool = True, **_) -> ToolResult:
    return _two_tower(ctx, inputs, "dcca", d, hidden, depth, epochs, batch_size, lr, standardize=standardize)


# ported from mmrl methods/fusion.py::two_tower (method clip)
@tool("clip_fusion")
def clip_fusion_tool(ctx: ToolContext, inputs: dict, d: int = 64, hidden: int = 256, depth: int = 2,
                     epochs: int = 100, batch_size: int = 256, lr: float = 1e-3, temperature: float = 0.07,
                     standardize: bool = True, **_) -> ToolResult:
    return _two_tower(ctx, inputs, "clip_fusion", d, hidden, depth, epochs, batch_size, lr, temperature, standardize)


# ported from mmrl methods/fusion.py::two_tower (method vicreg)
@tool("vicreg_fusion")
def vicreg_fusion_tool(ctx: ToolContext, inputs: dict, d: int = 64, hidden: int = 256, depth: int = 2,
                       epochs: int = 100, batch_size: int = 256, lr: float = 1e-3, standardize: bool = True,
                       **_) -> ToolResult:
    return _two_tower(ctx, inputs, "vicreg_fusion", d, hidden, depth, epochs, batch_size, lr, standardize=standardize)


# ported from mmrl methods/fusion.py::two_tower (method barlow)
@tool("barlow_fusion")
def barlow_fusion_tool(ctx: ToolContext, inputs: dict, d: int = 64, hidden: int = 256, depth: int = 2,
                       epochs: int = 100, batch_size: int = 256, lr: float = 1e-3, standardize: bool = True,
                       **_) -> ToolResult:
    return _two_tower(ctx, inputs, "barlow_fusion", d, hidden, depth, epochs, batch_size, lr, standardize=standardize)


class _MVAE(nn.Module):
    """Product-of-experts multimodal VAE (Wu & Goodman 2018) with Gaussian decoders."""

    def __init__(self, dims: dict[str, int], d, hidden, depth):
        super().__init__()
        self.enc = nn.ModuleDict({k: mlp(p, hidden, 2 * d, depth) for k, p in dims.items()})
        self.dec = nn.ModuleDict({k: mlp(d, hidden, p, depth) for k, p in dims.items()})

    def experts(self, xs):
        out = {}
        for k, x in xs.items():
            mu, lv = self.enc[k](x).chunk(2, -1)
            out[k] = (mu, lv.clamp(-8, 8))
        return out

    @staticmethod
    def poe(experts):
        """Product of Gaussian experts and the N(0, I) prior: precision-weighted mean."""
        mu0 = torch.zeros_like(experts[0][0])
        prec = [torch.ones_like(mu0)] + [torch.exp(-lv) for _, lv in experts]
        mus = [mu0] + [mu for mu, _ in experts]
        P = sum(prec)
        return sum(m * p for m, p in zip(mus, prec)) / P, -torch.log(P)

    def recon_ll(self, k, z, target):
        return (-0.5 * (self.dec[k](z) - target) ** 2).sum(-1)    # unit-variance Gaussian (standardized input)


# ported from mmrl methods/fusion.py::mvae (Gaussian likelihoods only)
@tool("mvae_fusion")
def mvae_fusion_tool(ctx: ToolContext, inputs: dict, d: int = 20, hidden: int = 256, depth: int = 2,
                     epochs: int = 150, batch_size: int = 256, lr: float = 1e-3, beta: float = 1.0,
                     standardize: bool = True, **_) -> ToolResult:
    A, B, Xa, Xb, names = _pair_inputs(ctx, inputs, "mvae_fusion", standardize)
    seed_everything(ctx.seed)
    dev = device()
    keys = ["a", "b"]
    try:
        net = _MVAE({"a": Xa.shape[1], "b": Xb.shape[1]}, d, hidden, depth).to(dev)
        X = {"a": to_t(Xa), "b": to_t(Xb)}
        tr = torch.as_tensor(ctx.train_idx, device=dev)
        va = torch.as_tensor(ctx.val_idx, device=dev)

        def elbo(rows, subset):
            ex = net.experts({k: X[k][rows] for k in subset})
            mu, lv = _MVAE.poe(list(ex.values()))
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if net.training else mu
            rec = sum(net.recon_ll(k, z, X[k][rows]) for k in keys)
            kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(-1)
            return (-(rec - beta * kl)).mean()

        def loss_on(rows):
            # joint ELBO plus each single-modality ELBO, so every expert alone maps into the shared space
            return elbo(rows, keys) + sum(elbo(rows, [k]) for k in keys)

        def step(bpos):
            net.train()
            return loss_on(tr[torch.as_tensor(bpos, device=dev)])

        def val():
            net.eval()
            with torch.no_grad():
                return float(loss_on(va[:1024]))

        hist = train_loop(list(net.parameters()), step, len(tr), epochs, batch_size, lr, ctx.deadline, ctx.seed,
                          val if len(va) >= 8 else None, patience=15)
        net.eval()
        J, P = [], {k: [] for k in keys}
        with torch.no_grad():
            for i in range(0, ctx.ds.n, 4096):
                ex = net.experts({k: X[k][i:i + 4096] for k in keys})
                J.append(_MVAE.poe(list(ex.values()))[0].cpu().numpy())
                for k in keys:
                    P[k].append(_MVAE.poe([ex[k]])[0].cpu().numpy())
    finally:
        _cleanup()
    out = _fusion_outputs("mvae_fusion", np.concatenate(P["a"]), np.concatenate(P["b"]), np.concatenate(J), names)
    return ToolResult(outputs=out, metrics=_hist_metrics(hist),
                      notes=["mvae_fusion: the fused embedding is the product-of-experts posterior mean of both views; "
                             "the paired views are each expert's posterior mean alone (Gaussian likelihoods on "
                             "standardized inputs)."] + _budget_note(hist, "mvae_fusion"))


# ================================================================ smoke cases

def _view(ds, m: str) -> Artifact:
    return Artifact("embedding", np.asarray(ds.modalities[m].X, np.float32), {"modality": m, "method": "raw(smoke)"})


def _one(params: dict):
    return lambda ds, ctx: ({"embedding": _view(ds, "m1")}, params)


def _two(params: dict):
    return lambda ds, ctx: ({"a": _view(ds, "m1"), "b": _view(ds, "m2")}, params)


_SSL_FAST = {"epochs": 5, "hidden": 64, "batch_size": 128}
SMOKE = {
    **{m: {"data": "synthetic", "build": _one(_SSL_FAST)} for m in ("simclr", "moco", "byol", "simsiam", "mae")},
    **{m: {"data": "synthetic", "build": _one({"d": 5})} for m in ("pls", "sir", "save", "spca", "nca")},
    "cpca": {"data": "synthetic", "build": _one({"d": 5})},
    "pcpca": {"data": "synthetic", "build": _one({"d": 5})},
    "clvm": {"data": "synthetic", "build": _one({"epochs": 50})},
    "gcn": {"data": "synthetic", "build": _one({"epochs": 20})},
    "gat": {"data": "synthetic", "build": _one({"epochs": 20})},
    **{m: {"data": "synthetic", "build": _two(_SSL_FAST)}
       for m in ("dcca", "clip_fusion", "vicreg_fusion", "barlow_fusion", "mvae_fusion")},
}
