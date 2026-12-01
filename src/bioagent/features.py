"""Per-modality preprocessing: turns raw modality data into a feature matrix.

Options per kind (the agent chooses them in the plan, `preprocess.<modality>`):
- rna_counts:  {"n_hvg": 2000, "scale": true}  library-size normalization to 1e4, log1p, highly
               variable genes (Seurat v3 flavour on counts), optional z-scoring (clipped at 10).
- atac_counts: {"n_peaks": 20000}  binarize, keep the most frequently open peaks, TF-IDF
               (Signac-style: term frequency x log(1 + n / peak frequency)), log1p.
- numeric:     {"scale": true}  standardization.
- image/text:  {"encoder": "biomedclip" | "openclip_vitb16"}  L2-normalized embeddings from the
               frozen pretrained CLIP image or text tower.

Results are cached per (modality, options) under <run>/features/ so candidates share them.
`counts_for` also exposes raw counts restricted to the selected features, for count likelihoods.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from .data import Dataset, Modality
from .utils import batches, device

ENCODERS = {
    "biomedclip": {"model": "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "pretrained": None,
                   "context_length": 256, "domain": "biomedical (PubMed figure-caption pairs, PMC-15M)"},
    "openclip_vitb16": {"model": "ViT-B-16", "pretrained": "laion2b_s34b_b88k", "context_length": 77,
                        "domain": "general web images (LAION-2B)"},
}
MAX_DENSE_ENTRIES = 4e8   # stage methods take dense float32 matrices; larger ATAC selections are rejected up front
DEFAULTS = {"rna_counts": {"n_hvg": 2000, "scale": True}, "atac_counts": {"n_peaks": 20000},
            "numeric": {"scale": True}, "image": {"encoder": "biomedclip"}, "text": {"encoder": "biomedclip"}}


def options_for(m: Modality, opts: dict | None) -> dict:
    o = dict(DEFAULTS[m.kind])
    o.update(opts or {})
    if m.kind in ("image", "text") and o["encoder"] not in ENCODERS:
        raise ValueError(f"unknown encoder {o['encoder']!r}; choose from {list(ENCODERS)}")
    return o


def _key(name: str, opts: dict) -> str:
    return name + "_" + hashlib.md5(json.dumps(opts, sort_keys=True).encode()).hexdigest()[:8]


def _normalize_log(X: sp.csr_matrix) -> sp.csr_matrix:
    lib = np.asarray(X.sum(1)).ravel()
    lib[lib == 0] = 1
    Y = sp.diags(1e4 / lib) @ X
    Y.data = np.log1p(Y.data)
    return sp.csr_matrix(Y, dtype=np.float32)


def select_hvg(X: sp.csr_matrix, n: int, train_idx: np.ndarray) -> np.ndarray:
    """Seurat-v3-style HVGs on training cells: rank genes by variance of standardized counts,
    standardized against a loess fit of log variance on log mean (fit here with a smoothing spline
    on binned means, which is close and dependency-free)."""
    Xt = X[train_idx]
    mean = np.asarray(Xt.mean(0)).ravel()
    sq = np.asarray(Xt.multiply(Xt).mean(0)).ravel()
    var = sq - mean ** 2
    ok = mean > 0
    lm, lv = np.log10(mean[ok]), np.log10(np.maximum(var[ok], 1e-12))
    # expected log variance from a binned-median trend (robust stand-in for the loess fit)
    bins = np.quantile(lm, np.linspace(0, 1, 41))
    which = np.clip(np.searchsorted(bins, lm) - 1, 0, 39)
    trend = np.array([np.median(lv[which == b]) if np.any(which == b) else np.nan for b in range(40)])
    centers = np.array([np.median(lm[which == b]) if np.any(which == b) else np.nan for b in range(40)])
    good = ~np.isnan(trend)
    exp_lv = np.interp(lm, centers[good], trend[good])
    score = np.full(X.shape[1], -np.inf)
    score[np.where(ok)[0]] = lv - exp_lv
    return np.sort(np.argsort(-score)[:n])


def tfidf(X: sp.csr_matrix) -> sp.csr_matrix:
    B = (X > 0).astype(np.float32)
    tf = sp.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), 1)) @ B
    idf = np.log1p(B.shape[0] / np.maximum(np.asarray(B.sum(0)).ravel(), 1))
    Y = sp.csr_matrix(tf @ sp.diags(idf), dtype=np.float32)
    Y.data = np.log1p(Y.data * 1e4)
    return Y


class FeatureStore:
    """Computes and caches per-modality feature matrices for a run."""

    def __init__(self, run_path: Path, ds: Dataset):
        self.dir = Path(run_path) / "features"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ds = ds

    def get(self, name: str, opts: dict | None = None) -> tuple[np.ndarray, dict]:
        """Dense float32 matrix (n x p) and a description of the preprocessing."""
        m = self.ds.modalities[name]
        o = options_for(m, opts)
        f = self.dir / (_key(name, o) + ".npz")
        if f.exists():
            d = np.load(f, allow_pickle=True)
            return d["X"], json.loads(str(d["desc"]))
        tr = self.ds.idx("train")
        if m.kind == "rna_counts":
            X = sp.csr_matrix(m.X)
            genes = select_hvg(X, min(o["n_hvg"], X.shape[1]), tr)
            Y = _normalize_log(X)[:, genes].toarray()
            desc = {"steps": ["library-size normalization (1e4)", "log1p",
                              f"{len(genes)} highly variable genes (training cells)"], "columns": genes.tolist()}
            if o.get("scale", True):
                mu, sd = Y[tr].mean(0), Y[tr].std(0) + 1e-6
                Y = np.clip((Y - mu) / sd, -10, 10)
                desc["steps"].append("z-score per gene (training statistics), clipped at 10")
        elif m.kind == "atac_counts":
            X = sp.csr_matrix(m.X)
            freq = np.asarray((X[tr] > 0).mean(0)).ravel()
            peaks = np.sort(np.argsort(-freq)[:min(o["n_peaks"], X.shape[1])])
            if X.shape[0] * len(peaks) > MAX_DENSE_ENTRIES:
                raise ValueError(f"{name}: {X.shape[0]} cells x {len(peaks)} peaks exceeds the dense limit of "
                                 f"{MAX_DENSE_ENTRIES:.0e} entries (~1.6 GB); lower preprocess.{name}.n_peaks to at "
                                 f"most {int(MAX_DENSE_ENTRIES // X.shape[0])}")
            Y = tfidf(X[:, peaks]).toarray()
            desc = {"steps": ["binarize", f"top {len(peaks)} most frequently open peaks (training cells)",
                              "TF-IDF (log1p)"], "columns": peaks.tolist()}
        elif m.kind == "numeric":
            Y = np.asarray(m.X, dtype=np.float32)
            desc = {"steps": []}
            if o.get("scale", True):
                Y = (Y - Y[tr].mean(0)) / (Y[tr].std(0) + 1e-6)
                desc["steps"].append("standardize (training statistics)")
        else:
            Y = encode_frozen(m, o["encoder"])
            desc = {"steps": [f"frozen {o['encoder']} {m.kind} tower ({ENCODERS[o['encoder']]['domain']})",
                              "L2-normalize"]}
        Y = np.asarray(Y, dtype=np.float32)
        np.savez_compressed(f, X=Y, desc=json.dumps(desc))
        return Y, desc

    def counts_for(self, name: str, opts: dict | None = None) -> np.ndarray:
        """Raw counts of the features selected by `get` (HVGs / peaks), for count likelihoods."""
        m = self.ds.modalities[name]
        _, desc = self.get(name, opts)
        X = sp.csr_matrix(m.X)[:, desc["columns"]]
        if m.kind == "atac_counts":
            X = (X > 0).astype(np.float32)
        return X.toarray().astype(np.float32)


# ================================================================ pretrained CLIP towers

_MODEL_CACHE: dict = {}


def load_clip(encoder: str):
    """(model, preprocess, tokenizer) for a registered encoder; cached per process."""
    import open_clip

    if encoder not in _MODEL_CACHE:
        spec = ENCODERS[encoder]
        if spec["pretrained"]:
            model, _, pre = open_clip.create_model_and_transforms(spec["model"], pretrained=spec["pretrained"])
        else:
            model, _, pre = open_clip.create_model_and_transforms(spec["model"])
        tok = open_clip.get_tokenizer(spec["model"])
        _MODEL_CACHE[encoder] = (model.eval(), pre, tok)
    return _MODEL_CACHE[encoder]


def image_tensor(items: list[bytes], pre) -> torch.Tensor:
    from PIL import Image

    return torch.stack([pre(Image.open(io.BytesIO(b)).convert("RGB")) for b in items])


def tokenize(texts: list[str], tok, encoder: str) -> torch.Tensor:
    return tok(texts, context_length=ENCODERS[encoder]["context_length"])


@torch.no_grad()
def encode_frozen(m: Modality, encoder: str, bs: int = 64) -> np.ndarray:
    model, pre, tok = load_clip(encoder)
    dev = device()
    model.to(dev)
    out = []
    for sl in batches(m.n, bs):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            if m.kind == "image":
                z = model.encode_image(image_tensor(m.X[sl], pre).to(dev))
            else:
                z = model.encode_text(tokenize(m.X[sl], tok, encoder).to(dev))
        out.append(torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy())
    model.cpu()
    torch.cuda.empty_cache()
    return np.concatenate(out)
