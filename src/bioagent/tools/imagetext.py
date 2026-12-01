"""Image-text tools: frozen CLIP encoding, cross-modal alignment (CCA, contrastive heads), pair-level
retrieval evaluation, near-duplicate QC, pair discordance, caption topics and term enrichment.

Conventions: a `paired_embedding` built from images and captions has view `a` = image and view `b` =
text, so `i2t` means a -> b retrieval and `t2i` means b -> a. Retrieval evaluates on one split with
the whole split as gallery (validation for selection, test once for the selected candidate).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import Artifact, ToolContext, ToolError, ToolResult, tool

BIOMEDCLIP_NOTE = ("BiomedCLIP was pretrained on PMC-15M figure-caption pairs from PubMed Central, the same source "
                   "ROCO/ROCOv2 is drawn from; some evaluation pairs may have been seen in pretraining, so absolute "
                   "retrieval numbers are optimistic relative to unseen data.")
KS = (1, 5, 10)
CURVE_KS = (1, 5, 10, 20, 50)
MAX_GALLERY = 20000          # dense similarity matrices above this size are refused
MED_STOP = ["image", "images", "figure", "fig", "arrow", "arrows", "arrowhead", "arrowheads", "shows", "showing",
            "shown", "show", "demonstrates", "demonstrating", "revealed", "reveals", "showed", "seen", "noted",
            "view", "panel", "case", "patient", "asterisk", "star", "circle"]


# ================================================================ helpers

def _norm(Z: np.ndarray) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float32)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


# provenance: ported from mmrl evaluate.pair_ranks (AI_agent_for_Multimodal_Representation_Learning)
def pair_ranks(S: np.ndarray) -> np.ndarray:
    """0-based rank of each query's true match (the diagonal of S), counting ties pessimistically:
    every other item scoring at least as high as the true match is ranked ahead of it, so a
    collapsed (constant) embedding gets the worst rank, not the best."""
    diag = np.diag(S)[:, None]
    return (S >= diag).sum(1) - 1


def retrieval_ranks(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cosine similarity matrix and 0-based ranks of the true partner in both directions."""
    if len(A) > MAX_GALLERY:
        raise ToolError(f"retrieval gallery of {len(A)} pairs exceeds {MAX_GALLERY}; evaluate on a smaller split")
    S = _norm(A) @ _norm(B).T
    return S, pair_ranks(S), pair_ranks(S.T)


def retrieval_summary(r_ab: np.ndarray, r_ba: np.ndarray, prefix: str = "") -> dict:
    """Recall@K per direction, mean bidirectional R@10 and median rank (1-based, pooled directions)."""
    out = {}
    for k in KS:
        out[f"{prefix}i2t_r{k}"] = float((r_ab < k).mean())
        out[f"{prefix}t2i_r{k}"] = float((r_ba < k).mean())
    out[f"{prefix}mean_r10"] = (out[f"{prefix}i2t_r10"] + out[f"{prefix}t2i_r10"]) / 2
    out[f"{prefix}median_rank"] = float(np.median(np.concatenate([r_ab, r_ba])) + 1)
    return out


def _r4(d: dict) -> dict:
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


# provenance: ported from mmrl downstream._clip_text
def clip_text(s: str, n: int = 160) -> str:
    """Shorten a caption at a word boundary, marking the cut with an ellipsis."""
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0].rstrip(",;:") + " ..."


def _modality_of_kind(ds, kind: str, prefer: str | None = None):
    """Name of a dataset modality of the given kind (the preferred name when it matches)."""
    if prefer and prefer in ds.modalities and ds.modalities[prefer].kind == kind:
        return prefer
    return next((k for k, m in ds.modalities.items() if m.kind == kind), None)


def _captions(ctx: ToolContext, pe: Artifact | None = None) -> list[str] | None:
    """Caption strings for the dataset rows (the paired view b when it names a text modality)."""
    mods = (pe.meta.get("modalities") if pe is not None else None) or [None, None]
    name = _modality_of_kind(ctx.ds, "text", mods[1] if len(mods) > 1 else None)
    if name is None or ctx.ds.modalities[name].n != ctx.ds.n:
        return None
    return list(ctx.ds.modalities[name].X)


def _paired(pe: Artifact) -> tuple[np.ndarray, np.ndarray]:
    A, B = np.asarray(pe.data["a"], np.float32), np.asarray(pe.data["b"], np.float32)
    if A.shape[0] != B.shape[0]:
        raise ToolError("paired_embedding views have different numbers of rows")
    return A, B


def _split_ok(ctx: ToolContext, idx: np.ndarray, split: str, min_n: int = 5) -> None:
    if len(idx) < min_n:
        raise ToolError(f"the {split} split has {len(idx)} samples; need at least {min_n}")


def _encoder_note(meta: dict) -> list[str]:
    enc = str(meta.get("encoder", "")) + " " + str(meta.get("source_encoder", ""))
    return [BIOMEDCLIP_NOTE] if "biomedclip" in enc else []


# ================================================================ 1. clip_encode

def _content_key(items: list, encoder: str, modality: str) -> str:
    """Cache key from encoder, modality, n and a hash of the first 32 items and the last one."""
    h = hashlib.md5()
    for x in list(items[:32]) + [items[-1]]:
        h.update(x if isinstance(x, bytes) else str(x).encode("utf-8"))
    return f"clip_{encoder}_{modality}_{len(items)}_{h.hexdigest()[:12]}"


def _encode_cached(ctx: ToolContext, items: list, kind: str, encoder: str) -> tuple[np.ndarray, bool]:
    """Frozen CLIP tower embeddings (L2-normalized) of a list of JPEG bytes or strings, cached on disk."""
    from ..data import Modality
    from ..features import ENCODERS, encode_frozen

    if encoder not in ENCODERS:
        raise ToolError(f"unknown encoder {encoder!r}; choose from {list(ENCODERS)}")
    d = Path(ctx.run_path) / "features"
    d.mkdir(parents=True, exist_ok=True)
    f = d / (_content_key(items, encoder, kind) + ".npy")
    if f.exists():
        return np.load(f), True
    Z = encode_frozen(Modality(kind, kind, list(items)), encoder, bs=64).astype(np.float32)
    np.save(f, Z)
    return Z, False


@tool("clip_encode")
def clip_encode(ctx: ToolContext, inputs: dict, encoder: str = "biomedclip", **_) -> ToolResult:
    from ..features import ENCODERS

    im, tx = inputs.get("images"), inputs.get("texts")
    if im is None and tx is None:
        raise ToolError("clip_encode needs `images` and/or `texts`")
    out, metrics, cached = {}, {}, []
    Zi = Zt = None
    if im is not None:
        Zi, c = _encode_cached(ctx, im.data, "image", encoder)
        cached.append(c)
        metrics["image_dim"] = int(Zi.shape[1])
    if tx is not None:
        Zt, c = _encode_cached(ctx, [str(t) for t in tx.data], "text", encoder)
        cached.append(c)
        metrics["text_dim"] = int(Zt.shape[1])
    meta = {"method": f"frozen {encoder}", "encoder": encoder, "domain": ENCODERS[encoder]["domain"]}
    if Zi is not None and Zt is not None:
        if len(Zi) != len(Zt):
            raise ToolError(f"{len(Zi)} images but {len(Zt)} texts; paired encoding needs one caption per image")
        names = [im.meta.get("modality", "image"), tx.meta.get("modality", "text")]
        out["paired_embedding"] = Artifact("paired_embedding", {"a": Zi, "b": Zt}, {**meta, "modalities": names})
        out["image"] = Artifact("embedding", Zi, {**meta, "modality": names[0]})
        out["text"] = Artifact("embedding", Zt, {**meta, "modality": names[1]})
        tr = ctx.train_idx
        metrics["matched_cosine_train"] = float(np.mean(np.sum(Zi[tr] * Zt[tr], 1))) if len(tr) else float("nan")
    else:
        Z, src = (Zi, im) if Zi is not None else (Zt, tx)
        out["embedding"] = Artifact("embedding", Z, {**meta, "modality": src.meta.get("modality",
                                                                                     "image" if Zi is not None else "text")})
    metrics["n"] = int(len(Zi if Zi is not None else Zt))
    metrics["from_cache"] = int(all(cached))
    notes = [BIOMEDCLIP_NOTE] if encoder == "biomedclip" else []
    return ToolResult(outputs=out, metrics=_r4(metrics), notes=notes)


# ================================================================ 2. view

@tool("view")
def view(ctx: ToolContext, inputs: dict, which: str = "a", **_) -> ToolResult:
    pe = inputs["paired_embedding"]
    A, B = _paired(pe)
    mods = pe.meta.get("modalities", ["a", "b"])
    if which == "a":
        Z, mod = A, mods[0]
    elif which == "b":
        Z, mod = B, mods[1]
    elif which in ("mean", "concat"):
        if which == "mean":
            if A.shape[1] != B.shape[1]:
                raise ToolError("which='mean' needs views of equal dimension; use 'concat'")
            Z = _norm((_norm(A) + _norm(B)) / 2)
        else:
            Z = np.concatenate([_norm(A), _norm(B)], 1)
        mod = "+".join(map(str, mods))
    else:
        raise ToolError("which must be one of a, b, mean, concat")
    meta = {k: v for k, v in pe.meta.items() if k != "modalities"}
    meta.update(modality=mod, view=which, method=f"{pe.meta.get('method', 'paired')} [{which}]")
    if which in ("mean", "concat"):
        meta["modalities"] = mods
    return ToolResult(outputs={"embedding": Artifact("embedding", Z, meta)}, metrics={"dim": int(Z.shape[1])})


# ================================================================ 3. cca_align

# provenance: ported from mmrl methods/fusion.cca (shrinkage made relative to the mean variance)
def cca_fit(A: np.ndarray, B: np.ndarray, tr: np.ndarray, d: int, reg: float):
    """Regularized CCA fitted on rows `tr`; returns centered projections W1, W2, means and canonical
    correlations. A ridge of `reg` x (mean variance) is added to each within-view covariance."""
    ma, mb = A[tr].mean(0), B[tr].mean(0)
    Ac, Bc = A[tr] - ma, B[tr] - mb
    n = len(tr)

    def shrink(S):
        return S + reg * (np.trace(S) / S.shape[0]) * np.eye(S.shape[0])

    S11 = shrink(Ac.T @ Ac / (n - 1))
    S22 = shrink(Bc.T @ Bc / (n - 1))
    S12 = Ac.T @ Bc / (n - 1)

    def inv_sqrt(S):
        w, v = np.linalg.eigh(S)
        return v @ np.diag(np.clip(w, 1e-10, None) ** -0.5) @ v.T

    i1, i2 = inv_sqrt(S11), inv_sqrt(S22)
    U, s, Vt = np.linalg.svd(i1 @ S12 @ i2)
    d = min(d, len(s))
    return i1 @ U[:, :d], i2 @ Vt[:d].T, ma, mb, s[:d]


@tool("cca_align")
def cca_align(ctx: ToolContext, inputs: dict, d: int = 64, reg: float = 0.1, power: float = 1.0, **_) -> ToolResult:
    pe = inputs["paired_embedding"]
    A, B = _paired(pe)
    tr = ctx.train_idx
    _split_ok(ctx, tr, "train", 10)
    if reg < 0:
        raise ToolError("reg must be >= 0")
    W1, W2, ma, mb, s = cca_fit(A.astype(np.float64), B.astype(np.float64), tr, int(d), float(reg))
    # weight canonical dimensions by correlation^power so weakly correlated directions count less in cosine
    w = np.clip(s, 1e-6, None) ** power
    U, V = ((A - ma) @ W1) * w, ((B - mb) @ W2) * w
    meta = {k: v for k, v in pe.meta.items()}
    meta.update(method=f"CCA (d={len(s)}, reg={reg}) on {pe.meta.get('method', 'paired embedding')}",
                source_encoder=pe.meta.get("encoder", ""))
    out = {"paired_embedding": Artifact("paired_embedding", {"a": _norm(U), "b": _norm(V)}, meta)}
    return ToolResult(outputs=out,
                      metrics={"d": int(len(s)), "canon_corr_1": round(float(s[0]), 4),
                               "canon_corr_mean": round(float(s.mean()), 4)},
                      notes=_encoder_note(pe.meta))


# ================================================================ 4. contrastive_align

def _projection_heads(pa: int, pb: int, d: int, hidden: int, init_a: np.ndarray, init_b: np.ndarray):
    """Two residual projection heads h(x) = x (W0 + Delta) + MLP(x); W0 is a fixed initial map
    (identity or CCA), Delta and the MLP's last layer start at zero, so training starts exactly at
    the initial embedding and weight decay pulls towards it."""
    import torch
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self, p, W0):
            super().__init__()
            self.register_buffer("W0", torch.as_tensor(W0, dtype=torch.float32))
            self.delta = nn.Parameter(torch.zeros(p, d))
            self.mlp = nn.Sequential(nn.Linear(p, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, d))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        def forward(self, x):
            return x @ (self.W0 + self.delta) + self.mlp(x)

    return nn.ModuleDict({"a": Head(pa, init_a), "b": Head(pb, init_b)})


def _info_nce(a, b, temperature):
    # provenance: ported from mmrl methods/base.info_nce (symmetric CLIP loss)
    import torch
    import torch.nn.functional as F

    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a @ b.T / temperature
    t = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t))


# provenance: adapted from mmrl methods/fusion.two_tower (method "clip") and methods/base.train_loop
@tool("contrastive_align")
def contrastive_align(ctx: ToolContext, inputs: dict, d: int = 0, epochs: int = 60, temperature: float = 0.02,
                      lr: float = 1e-4, batch_size: int = 256, hidden: int = 512, weight_decay: float = 1e-2,
                      patience: int = 8, **_) -> ToolResult:
    import copy

    import torch

    from ..utils import device, seed_everything

    pe = inputs["paired_embedding"]
    A, B = _paired(pe)
    tr, va = ctx.train_idx, ctx.val_idx
    _split_ok(ctx, tr, "train", 16)
    seed_everything(ctx.seed)
    pa, pb = A.shape[1], B.shape[1]
    d = int(d) if d else (pa if pa == pb else min(pa, pb, 64))
    if pa == pb == d:
        Wa, Wb, init = np.eye(pa), np.eye(pb), "identity (frozen embedding)"
    else:  # dimensions differ: start from the CCA solution instead of the identity
        Wa, Wb, _, _, s = cca_fit(A.astype(np.float64), B.astype(np.float64), tr, d, 0.1)
        d = Wa.shape[1]
        Wa, Wb, init = Wa * s, Wb * s, "CCA"
    dev = device()
    net = _projection_heads(pa, pb, d, hidden, Wa, Wb).to(dev)
    XA, XB = torch.as_tensor(A, device=dev), torch.as_tensor(B, device=dev)
    tr_t = torch.as_tensor(tr, device=dev)
    va_t = torch.as_tensor(va[:4096], device=dev)
    use_val = len(va) >= 8

    def loss_on(rows):
        return _info_nce(net["a"](XA[rows]), net["b"](XB[rows]), temperature)

    def val_loss():
        net.eval()
        with torch.no_grad():
            return float(loss_on(va_t))

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1))
    rng = np.random.default_rng(ctx.seed)
    bs = int(min(batch_size, len(tr)))
    v0 = val_loss() if use_val else float("nan")
    best, best_state, best_ep, bad = v0, copy.deepcopy(net.state_dict()), 0, 0
    hist_tr, by_deadline, ep = [], False, 0
    for ep in range(1, int(epochs) + 1):
        net.train()
        perm = rng.permutation(len(tr))
        tot, nb = 0.0, 0
        for i in range(0, len(tr) - bs + 1, bs):  # drop the last partial batch (InfoNCE needs negatives)
            loss = loss_on(tr_t[torch.as_tensor(perm[i:i + bs], device=dev)])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot, nb = tot + float(loss.detach()), nb + 1
            if ctx.deadline.expired():
                by_deadline = True
                break
        sched.step()
        hist_tr.append(tot / max(nb, 1))
        if use_val:
            v = val_loss()
            if v < best - 1e-4:
                best, best_state, best_ep, bad = v, copy.deepcopy(net.state_dict()), ep, 0
            else:
                bad += 1
        else:  # no validation pairs: keep the last state
            best_state, best_ep = copy.deepcopy(net.state_dict()), ep
        if by_deadline or bad >= patience:
            break
    # keep the state with the lowest validation loss; epoch 0 is the untrained (initial) map
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        Za = torch.cat([net["a"](XA[i:i + 4096]) for i in range(0, len(XA), 4096)]).cpu().numpy()
        Zb = torch.cat([net["b"](XB[i:i + 4096]) for i in range(0, len(XB), 4096)]).cpu().numpy()
    del net, XA, XB
    torch.cuda.empty_cache()
    meta = dict(pe.meta)
    meta.update(method=f"contrastive heads (InfoNCE, d={d}, init {init}) on {pe.meta.get('method', 'paired embedding')}",
                source_encoder=pe.meta.get("encoder", ""))
    notes = _encoder_note(pe.meta)
    notes.append("contrastive_align early-stops on the validation InfoNCE loss; validation retrieval metrics of "
                 "this candidate are therefore mildly optimistic (the test split stays untouched).")
    if best_ep == 0 and use_val:
        notes.append("contrastive_align: training never lowered the validation loss; the initial (untrained) map "
                     "was returned.")
    return ToolResult(outputs={"paired_embedding": Artifact("paired_embedding", {"a": _norm(Za), "b": _norm(Zb)},
                                                            meta)},
                      metrics=_r4({"d": int(d), "epochs_run": ep, "best_epoch": best_ep, "val_loss_init": v0,
                                   "val_loss_best": best, "train_loss_last": hist_tr[-1] if hist_tr else float("nan"),
                                   "stopped_by_deadline": int(by_deadline)}),
                      notes=notes)


# ================================================================ 5. retrieval_compare

def _recall_curve(r_ab, r_ba, ks=CURVE_KS) -> list[float]:
    r = np.concatenate([r_ab, r_ba])
    return [float((r < k).mean()) for k in ks]


@tool("retrieval_compare")
def retrieval_compare(ctx: ToolContext, inputs: dict, **_) -> ToolResult:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    va = ctx.val_idx
    _split_ok(ctx, va, "validation", 5)
    N = len(va)
    per, curves, notes = {}, {}, []
    for name, pe in inputs["candidates"].items():
        A, B = _paired(pe)
        _, r_ab, r_ba = retrieval_ranks(A[va], B[va])
        per[name] = _r4(retrieval_summary(r_ab, r_ba))
        curves[name] = _recall_curve(r_ab, r_ba)
        for n in _encoder_note(pe.meta):
            if n not in notes:
                notes.append(n)
    hib = {f"{d}_r{k}": True for d in ("i2t", "t2i") for k in KS}
    hib.update(mean_r10=True, median_rank=False)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, c in curves.items():
        ax.plot(CURVE_KS, c, marker="o", label=name)
    ax.plot(CURVE_KS, [min(1.0, k / N) for k in CURVE_KS], "k--", lw=1, label="random (K/N)")
    ax.set_xscale("log")
    ax.set_xticks(CURVE_KS, [str(k) for k in CURVE_KS])
    ax.set_xlabel("K")
    ax.set_ylabel("Recall@K (mean of both directions)")
    ax.set_ylim(0, 1)
    ax.set_title(f"Cross-modal retrieval, validation split (gallery = {N} pairs)")
    ax.legend(fontsize=8)
    p = ctx.figure("recall_curves")
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    metrics = {"per_candidate": per, "higher_is_better": hib, "n_pairs": int(N),
               **{f"random_r{k}": round(min(1.0, k / N), 4) for k in KS}}
    return ToolResult(metrics=metrics, figures=[ctx.rel(p)], notes=notes)


# ================================================================ 6. retrieval_test

def _example_figure(ctx: ToolContext, rows: list[tuple[int, str]], caps: list[str], r_ab, r_ba, idx) -> str | None:
    """Grid of example image/caption pairs (title = best hit / worst miss with ranks)."""
    import io
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    name = _modality_of_kind(ctx.ds, "image")
    if name is None or ctx.ds.modalities[name].n != ctx.ds.n or not rows:
        return None
    X = ctx.ds.modalities[name].X
    fig, axes = plt.subplots(1, len(rows), figsize=(3.4 * len(rows), 4.6))
    axes = np.atleast_1d(axes)
    for ax, (j, kind) in zip(axes, rows):
        ax.imshow(Image.open(io.BytesIO(X[idx[j]])).convert("RGB"))
        ax.set_axis_off()
        cap = "\n".join(textwrap.wrap(clip_text(caps[idx[j]], 150), 38)) if caps else ""
        ax.set_title(f"{kind}\ni2t rank {r_ab[j] + 1}, t2i rank {r_ba[j] + 1}", fontsize=9)
        ax.text(0.5, -0.03, cap, transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
    p = ctx.figure("examples")
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return ctx.rel(p)


@tool("retrieval_test")
def retrieval_test(ctx: ToolContext, inputs: dict, **_) -> ToolResult:
    pe = inputs["paired_embedding"]
    A, B = _paired(pe)
    te = ctx.test_idx
    _split_ok(ctx, te, "test", 5)
    N = len(te)
    S, r_ab, r_ba = retrieval_ranks(A[te], B[te])
    m = retrieval_summary(r_ab, r_ba)
    # null: captions shuffled across test pairs (what pairing-free embeddings would score)
    perm = np.random.default_rng(ctx.seed).permutation(N)
    _, n_ab, n_ba = retrieval_ranks(A[te], B[te][perm])
    m.update(retrieval_summary(n_ab, n_ba, prefix="null_"))
    m.update(n_pairs=N, **{f"random_r{k}": min(1.0, k / N) for k in KS},
             matched_cosine_mean=float(np.mean(np.diag(S))),
             alignment_gap=float(np.diag(S).mean() - S[~np.eye(N, dtype=bool)].mean()))
    caps = _captions(ctx, pe)
    ids = ctx.ds.obs.index.to_numpy()
    worst_score = (r_ab + r_ba) / 2
    worst = np.argsort(-worst_score, kind="stable")[:5]
    tab = pd.DataFrame({"id": [str(ids[te[j]]) for j in worst], "i2t_rank": r_ab[worst] + 1,
                        "t2i_rank": r_ba[worst] + 1, "matched_cosine": np.round(np.diag(S)[worst], 4),
                        "caption": [clip_text(caps[te[j]]) if caps else "" for j in worst]})
    # examples: the two best hits (rank 1 both ways, highest matched cosine) and the two worst misses
    best_order = np.lexsort((-np.diag(S), worst_score))
    rows = [(int(j), "best hit") for j in best_order[:2]] + [(int(j), "worst miss") for j in worst[:2]]
    fig = _example_figure(ctx, rows, caps, r_ab, r_ba, te)
    notes = _encoder_note(pe.meta) + [f"Test-split retrieval over a gallery of {N} pairs; run once on the selected "
                                      "candidate (selection used the validation split)."]
    return ToolResult(outputs={"table": Artifact("table", tab, {"description": "five worst-ranked test pairs"})},
                      metrics=_r4(m), figures=[fig] if fig else [], tables={"worst_pairs": tab.to_dict("records")},
                      notes=notes)


# ================================================================ 7. near_duplicates

def _max_cos(Q: np.ndarray, G: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Nearest gallery row (cosine) for each query row, in chunks to bound memory."""
    Q, G = _norm(Q), _norm(G)
    best, arg = np.empty(len(Q), np.float32), np.empty(len(Q), int)
    for i in range(0, len(Q), chunk):
        S = Q[i:i + chunk] @ G.T
        arg[i:i + chunk] = S.argmax(1)
        best[i:i + chunk] = S[np.arange(len(S)), arg[i:i + chunk]]
    return best, arg


@tool("near_duplicates")
def near_duplicates(ctx: ToolContext, inputs: dict, threshold: float = 0.95, **_) -> ToolResult:
    E = inputs["embedding"]
    Z = np.asarray(E.data, np.float32)
    tr = ctx.train_idx
    _split_ok(ctx, tr, "train", 1)
    ids = ctx.ds.obs.index.to_numpy()
    m, rows = {"threshold": float(threshold)}, []
    for split, idx in (("val", ctx.val_idx), ("test", ctx.test_idx)):
        if not len(idx):
            continue
        c, j = _max_cos(Z[idx], Z[tr])
        hit = c > threshold
        m[f"{split}_near_dup_frac"] = float(hit.mean())
        m[f"{split}_near_dup_n"] = int(hit.sum())
        m[f"{split}_nn_cosine_median"] = float(np.median(c))
        for q in np.where(hit)[0]:
            rows.append({"split": split, "id": str(ids[idx[q]]), "train_id": str(ids[tr[j[q]]]),
                         "kind": "embedding", "cosine": round(float(c[q]), 4)})
    tx = inputs.get("texts")
    if tx is not None:
        caps = [" ".join(str(t).lower().split()) for t in tx.data]
        train_caps: dict[str, int] = {}
        for i in tr:
            train_caps.setdefault(caps[i], i)
        for split, idx in (("val", ctx.val_idx), ("test", ctx.test_idx)):
            dup = [i for i in idx if caps[i] in train_caps]
            m[f"{split}_exact_dup_captions"] = int(len(dup))
            for i in dup:
                rows.append({"split": split, "id": str(ids[i]), "train_id": str(ids[train_caps[caps[i]]]),
                             "kind": "identical caption", "cosine": float("nan")})
        m["train_internal_dup_captions"] = int(len(tr) - len(train_caps))
    tab = pd.DataFrame(rows, columns=["split", "id", "train_id", "kind", "cosine"])
    if len(tab):
        tab = tab.sort_values(["kind", "cosine"], ascending=[True, False]).reset_index(drop=True)
    notes = [f"Near-duplicate audit: val/test items whose nearest training item has cosine > {threshold} in the "
             f"{E.meta.get('method', 'given')} embedding. Leaked or duplicated items inflate held-out retrieval and "
             "classification scores; scores are only comparable with published benchmarks on the same split."]
    return ToolResult(outputs={"table": Artifact("table", tab, {"description": "near-duplicate / duplicate-caption pairs"})},
                      metrics=_r4(m), tables={"duplicates_head": tab.head(20).to_dict("records")}, notes=notes)


# ================================================================ 8. pair_discordance

def _discordance(A: np.ndarray, B: np.ndarray, method: str, seed: int, n_ref: int = 2000) -> np.ndarray:
    """1 - matched cosine; with method 'zscore', the matched cosine standardized against each item's
    cosines to a reference sample of mismatched partners (both directions averaged, sign flipped),
    which removes hubness (items similar to everything)."""
    An, Bn = _norm(A), _norm(B)
    cos = np.sum(An * Bn, 1)
    if method == "cosine":
        return 1 - cos
    if method != "zscore":
        raise ToolError("method must be 'cosine' or 'zscore'")
    rng = np.random.default_rng(seed)
    ref = rng.choice(len(A), min(n_ref, len(A)), replace=False)
    z = np.zeros(len(A))
    for i in range(0, len(A), 2048):
        sl = slice(i, i + 2048)
        for S in (An[sl] @ Bn[ref].T, Bn[sl] @ An[ref].T):
            z[sl] += (cos[sl] - S.mean(1)) / (S.std(1) + 1e-6)
    return -z / 2


@tool("pair_discordance")
def pair_discordance(ctx: ToolContext, inputs: dict, method: str = "cosine", stress_frac: float = 0.05, **_) -> ToolResult:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score

    pe = inputs["paired_embedding"]
    A, B = _paired(pe)
    score = np.zeros(len(A))
    for s in ("train", "val", "test"):  # zscore references stay within a split
        idx = ctx.ds.idx(s)
        if len(idx):
            score[idx] = _discordance(A[idx], B[idx], method, ctx.seed)
    m = {f"{s}_score_mean": float(score[ctx.ds.idx(s)].mean()) for s in ("train", "val", "test")
         if len(ctx.ds.idx(s))}
    # synthetic stress test: swap the captions of k% of test pairs among themselves and ask whether the
    # score ranks the swapped (artificially discordant) pairs first
    te = ctx.test_idx
    rng = np.random.default_rng(ctx.seed)
    k = max(2, int(round(stress_frac * len(te))))
    s_test = None
    if len(te) >= 10 and k < len(te):
        sel = rng.choice(len(te), k, replace=False)
        Bs = B[te].copy()
        Bs[sel] = Bs[np.roll(sel, 1)]  # cyclic shift among the selected: every selected pair gets a wrong caption
        s_test = _discordance(A[te], Bs, method, ctx.seed)
        y = np.zeros(len(te), int)
        y[sel] = 1
        m["stress_auroc"] = float(roc_auc_score(y, s_test))
        m["stress_n_swapped"] = int(k)
    caps = _captions(ctx, pe)
    ids = ctx.ds.obs.index.to_numpy()
    top = te[np.argsort(-score[te], kind="stable")[:20]]
    tab = pd.DataFrame({"id": [str(ids[i]) for i in top], "score": np.round(score[top], 4),
                        "caption": [clip_text(caps[i]) if caps else "" for i in top]})
    fig, axes = plt.subplots(1, 2 if s_test is not None else 1, figsize=(10 if s_test is not None else 5.5, 3.8))
    axes = np.atleast_1d(axes)
    for s in ("train", "val", "test"):
        idx = ctx.ds.idx(s)
        if len(idx):
            axes[0].hist(score[idx], bins=40, density=True, histtype="step", lw=1.5, label=f"{s} (n={len(idx)})")
    axes[0].set_xlabel(f"discordance score ({method})")
    axes[0].set_ylabel("density")
    axes[0].set_title("Pair discordance by split")
    axes[0].legend(fontsize=8)
    if s_test is not None:
        axes[1].hist(s_test[y == 0], bins=40, density=True, alpha=0.6, label="intact test pairs")
        axes[1].hist(s_test[y == 1], bins=20, density=True, alpha=0.6, label="swapped captions")
        axes[1].set_title(f"Synthetic stress test ({k} swapped): AUROC {m['stress_auroc']:.3f}")
        axes[1].set_xlabel("discordance score")
        axes[1].legend(fontsize=8)
    p = ctx.figure("discordance")
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    notes = _encoder_note(pe.meta) + [
        f"stress_auroc is a synthetic stress test: {stress_frac:.0%} of test captions were swapped among themselves; "
        "it shows the score can detect gross mismatches, not that naturally discordant pairs are errors."]
    return ToolResult(outputs={"scores": Artifact("scores", score, {"direction": "higher = more discordant",
                                                                    "method": f"pair discordance ({method})"}),
                               "table": Artifact("table", tab, {"description": "20 most discordant test pairs"})},
                      metrics=_r4(m), figures=[ctx.rel(p)], tables={"top_discordant": tab.to_dict("records")},
                      notes=notes)


# ================================================================ 9. topic_model

def _stop_words() -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return sorted(set(ENGLISH_STOP_WORDS) | set(MED_STOP))


def _clean(t: str) -> str:
    # drop numbers and stray symbols so tokens are words
    return re.sub(r"[^a-z\- ]+", " ", str(t).lower())


@tool("topic_model")
def topic_model(ctx: ToolContext, inputs: dict, n_topics: int = 8, min_df: int = 3, **_) -> ToolResult:
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [_clean(t) for t in inputs["texts"].data]
    tr = ctx.train_idx
    _split_ok(ctx, tr, "train", max(10, n_topics))
    vec = TfidfVectorizer(stop_words=_stop_words(), min_df=min(min_df, max(1, len(tr) // 20)), max_df=0.5,
                          ngram_range=(1, 2), token_pattern=r"(?u)\b[a-z][a-z\-]{2,}\b", sublinear_tf=True)
    try:
        Xtr = vec.fit_transform([texts[i] for i in tr])
    except ValueError as e:
        raise ToolError(f"topic_model: no usable vocabulary in the training texts ({e})")
    if Xtr.shape[1] < n_topics:
        raise ToolError(f"vocabulary of {Xtr.shape[1]} terms is smaller than n_topics={n_topics}; lower n_topics")
    nmf = NMF(n_components=int(n_topics), init="nndsvda", random_state=ctx.seed, max_iter=500)
    nmf.fit(Xtr)
    W = nmf.transform(vec.transform(texts))
    terms = np.asarray(vec.get_feature_names_out())
    top = [terms[np.argsort(-h)[:10]] for h in nmf.components_]
    names = [f"T{k + 1}:{'_'.join(t[:2])}" for k, t in enumerate(top)]
    lab = np.array([names[k] for k in W.argmax(1)], dtype=object)
    lab[W.max(1) <= 0] = ""
    lab = lab.astype(str)
    vals, cnt = np.unique(lab[lab != ""], return_counts=True)
    size = dict(zip(vals, cnt))
    tab = pd.DataFrame({"topic": names, "n_texts": [int(size.get(nm, 0)) for nm in names],
                        "top_terms": [", ".join(t) for t in top]})
    frac = np.array([size.get(nm, 0) for nm in names]) / max(1, (lab != "").sum())
    m = {"n_topics": int(n_topics), "vocabulary": int(Xtr.shape[1]),
         "reconstruction_error": float(nmf.reconstruction_err_),
         "reconstruction_error_rel": float(nmf.reconstruction_err_ / (np.sqrt(Xtr.multiply(Xtr).sum()) + 1e-12)),
         "smallest_topic_frac": float(frac.min()), "largest_topic_frac": float(frac.max()),
         "unassigned_frac": float((lab == "").mean())}
    return ToolResult(outputs={"labels": Artifact("labels", lab, {"kind": "cluster", "method": f"NMF topics (k={n_topics})"}),
                               "table": Artifact("table", tab, {"description": "top 10 terms per topic"})},
                      metrics=_r4(m), tables={"topics": tab.to_dict("records")},
                      notes=["Topics: TF-IDF (unigrams + bigrams, English and figure-language stop words) and NMF "
                             "fitted on training texts; every text gets its dominant topic."])


# ================================================================ 10. term_enrichment

def log_odds_dirichlet(y_g: np.ndarray, y_r: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008, eq. 16-22):
    delta_w = log((y_gw + a_w) / (n_g + a0 - y_gw - a_w)) - log((y_rw + a_w) / (n_r + a0 - y_rw - a_w)),
    var ~= 1 / (y_gw + a_w) + 1 / (y_rw + a_w); returns (delta, z = delta / sqrt(var))."""
    a0, ng, nr = prior.sum(), y_g.sum(), y_r.sum()
    d = (np.log((y_g + prior) / (ng + a0 - y_g - prior)) - np.log((y_r + prior) / (nr + a0 - y_r - prior)))
    var = 1 / (y_g + prior) + 1 / (y_r + prior)
    return d, d / np.sqrt(var)


@tool("term_enrichment")
def term_enrichment(ctx: ToolContext, inputs: dict, top_n: int = 10, prior_weight: float = 0.1, min_df: int = 3,
                    **_) -> ToolResult:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import CountVectorizer

    texts = [_clean(t) for t in inputs["texts"].data]
    lab = np.asarray(inputs["labels"].data).astype(str)
    if len(lab) != len(texts):
        raise ToolError(f"{len(texts)} texts but {len(lab)} labels; both must cover the same samples")
    keep = np.where(lab != "")[0]
    groups = sorted(set(lab[keep]))
    if len(groups) < 2:
        raise ToolError("term_enrichment needs at least two groups in `labels`")
    vec = CountVectorizer(stop_words=_stop_words(), min_df=min(min_df, max(1, len(keep) // 50)), ngram_range=(1, 2),
                          token_pattern=r"(?u)\b[a-z][a-z\-]{2,}\b")
    try:
        X = vec.fit_transform([texts[i] for i in keep]).tocsr()
    except ValueError as e:
        raise ToolError(f"term_enrichment: no usable vocabulary ({e})")
    terms = np.asarray(vec.get_feature_names_out())
    total = np.asarray(X.sum(0)).ravel().astype(float)
    prior = prior_weight * total + 0.01   # informative prior from the pooled corpus counts
    docs = (X > 0)
    rows, n_sig, Z = [], [], {}
    for g in groups:
        ing = lab[keep] == g
        y_g = np.asarray(X[ing].sum(0)).ravel().astype(float)
        delta, z = log_odds_dirichlet(y_g, total - y_g, prior)
        Z[g] = z
        n_sig.append(int((np.abs(z) > 3).sum()))
        df_g = np.asarray(docs[ing].mean(0)).ravel()
        for j in np.argsort(-z)[:top_n]:
            if z[j] <= 0:
                break
            rows.append({"group": g, "term": terms[j], "z": round(float(z[j]), 3), "log_odds": round(float(delta[j]), 3),
                         "count_in_group": int(y_g[j]), "doc_frac_in_group": round(float(df_g[j]), 3),
                         "n_group": int(ing.sum())})
    tab = pd.DataFrame(rows, columns=["group", "term", "z", "log_odds", "count_in_group", "doc_frac_in_group", "n_group"])
    # heatmap: top 3 terms of each group (union) x groups, z-scores
    sel = list(dict.fromkeys(t for g in groups for t in tab.loc[tab.group == g, "term"].head(3)))
    pos = {t: i for i, t in enumerate(terms)}
    H = np.array([[Z[g][pos[t]] for g in groups] for t in sel]) if sel else np.zeros((0, len(groups)))
    figs = []
    if len(sel):
        fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(groups), 1.2 + 0.28 * len(sel)))
        lim = max(3.0, float(np.nanpercentile(np.abs(H), 98)))
        im = ax.imshow(H, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_yticks(range(len(sel)), sel, fontsize=8)
        ax.set_xticks(range(len(groups)), groups, rotation=60, ha="right", fontsize=8)
        fig.colorbar(im, ax=ax, label="log-odds z (group vs rest)", shrink=0.8)
        ax.set_title("Enriched terms per group")
        p = ctx.figure("enrichment_heatmap")
        fig.savefig(p, dpi=120, bbox_inches="tight")
        plt.close(fig)
        figs.append(ctx.rel(p))
    src = inputs["labels"].meta
    notes = ["Term enrichment: weighted log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008), "
             "each group against all others; z-scores are not corrected for multiple testing (rank, do not test).",
             "Circularity: if the groups were derived from text or joint image-text embeddings, enriched words are "
             "partly the cause of the grouping; cluster on image-only embeddings before enrichment to learn what the "
             f"images group by. Groups here: {src.get('method', src.get('kind', 'given labels'))}."]
    return ToolResult(outputs={"table": Artifact("table", tab, {"description": f"top {top_n} enriched terms per group"})},
                      metrics=_r4({"n_groups": len(groups), "vocabulary": int(len(terms)),
                                   "median_terms_abs_z_gt3": float(np.median(n_sig))}),
                      figures=figs, tables={"enriched_terms": tab.groupby("group").head(5).to_dict("records")},
                      notes=notes)


# ================================================================ 11. cluster_topic_agreement

@tool("cluster_topic_agreement")
def cluster_topic_agreement(ctx: ToolContext, inputs: dict, **_) -> ToolResult:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    a = np.asarray(inputs["a"].data).astype(str)
    b = np.asarray(inputs["b"].data).astype(str)
    if len(a) != len(b):
        raise ToolError("the two label sets cover different numbers of samples")
    ok = (a != "") & (b != "")
    if ok.sum() < 2:
        raise ToolError("fewer than two samples are assigned in both label sets")
    ct = pd.crosstab(pd.Series(a[ok], name="a"), pd.Series(b[ok], name="b"))
    m = {"nmi": float(normalized_mutual_info_score(a[ok], b[ok])), "ari": float(adjusted_rand_score(a[ok], b[ok])),
         "n_a": int(ct.shape[0]), "n_b": int(ct.shape[1]), "n_compared": int(ok.sum())}
    R = ct.to_numpy() / ct.to_numpy().sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.5 + 0.5 * ct.shape[1], 1.2 + 0.35 * ct.shape[0]))
    im = ax.imshow(R, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(ct.shape[1]), [str(c)[:28] for c in ct.columns], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(ct.shape[0]), [str(c)[:28] for c in ct.index], fontsize=8)
    ax.set_xlabel(str(inputs["b"].meta.get("method", "b")))
    ax.set_ylabel(str(inputs["a"].meta.get("method", "a")))
    fig.colorbar(im, ax=ax, label="row fraction", shrink=0.8)
    ax.set_title(f"Agreement: NMI {m['nmi']:.3f}, ARI {m['ari']:.3f}")
    p = ctx.figure("contingency")
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return ToolResult(outputs={"table": Artifact("table", ct.reset_index(), {"description": "contingency table"})},
                      metrics=_r4(m), figures=[ctx.rel(p)])


# ================================================================ smoke cases

def _smoke_paired(ds, ctx):
    from ..invoke import data_artifact, invoke

    r = invoke("clip_encode", ctx, {"images": data_artifact(ds, "image"), "texts": data_artifact(ds, "text")})
    return r.outputs


def _smoke_leiden_on_image(ds, ctx):
    from ..invoke import invoke

    img = _smoke_paired(ds, ctx)["image"]
    g = invoke("knn_graph", ctx, {"embedding": img}, {"k": 10}).outputs["graph"]
    return invoke("leiden", ctx, {"graph": g}).outputs["labels"]


def _texts(ds):
    from ..invoke import data_artifact

    return data_artifact(ds, "text")


def _images(ds):
    from ..invoke import data_artifact

    return data_artifact(ds, "image")


def _smoke_topics(ds, ctx):
    from ..invoke import invoke

    return invoke("topic_model", ctx, {"texts": _texts(ds)}, {"n_topics": 4, "min_df": 2}).outputs["labels"]


SMOKE = {
    "clip_encode": {"data": "roco", "build": lambda ds, ctx: (
        {"images": _images(ds), "texts": _texts(ds)},
        {"encoder": "biomedclip"})},
    "view": {"data": "roco", "build": lambda ds, ctx: ({"paired_embedding": _smoke_paired(ds, ctx)["paired_embedding"]},
                                                       {"which": "a"})},
    "cca_align": {"data": "roco", "build": lambda ds, ctx: (
        {"paired_embedding": _smoke_paired(ds, ctx)["paired_embedding"]}, {"d": 16})},
    "contrastive_align": {"data": "roco", "build": lambda ds, ctx: (
        {"paired_embedding": _smoke_paired(ds, ctx)["paired_embedding"]}, {"epochs": 5, "batch_size": 32})},
    "retrieval_compare": {"data": "roco", "build": lambda ds, ctx: (
        {"candidates": {"frozen": _smoke_paired(ds, ctx)["paired_embedding"]}}, {})},
    "retrieval_test": {"data": "roco", "build": lambda ds, ctx: (
        {"paired_embedding": _smoke_paired(ds, ctx)["paired_embedding"]}, {})},
    "near_duplicates": {"data": "roco", "build": lambda ds, ctx: (
        {"embedding": _smoke_paired(ds, ctx)["image"], "texts": _texts(ds)}, {})},
    "pair_discordance": {"data": "roco", "build": lambda ds, ctx: (
        {"paired_embedding": _smoke_paired(ds, ctx)["paired_embedding"]}, {"stress_frac": 0.2})},
    "topic_model": {"data": "roco", "build": lambda ds, ctx: ({"texts": _texts(ds)}, {"n_topics": 4, "min_df": 2})},
    "term_enrichment": {"data": "roco", "build": lambda ds, ctx: (
        {"texts": _texts(ds), "labels": _smoke_leiden_on_image(ds, ctx)}, {"min_df": 2})},
    "cluster_topic_agreement": {"data": "roco", "build": lambda ds, ctx: (
        {"a": _smoke_leiden_on_image(ds, ctx), "b": _smoke_topics(ds, ctx)}, {})},
}
