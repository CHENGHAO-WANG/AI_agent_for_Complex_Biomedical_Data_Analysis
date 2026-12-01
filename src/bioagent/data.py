"""Multimodal datasets: loading, splitting and profiling.

A `Dataset` holds paired modalities (same samples, same order), a sample table (`obs`) with
optional label and foreground/background columns, optional spatial coordinates, and a split.
Built-ins: `pbmc_multiome` (10x Multiome PBMC 10k, RNA + ATAC), `roco` (ROCOv2 radiology image +
caption subset), `synthetic` (small paired numeric data for tests). Files: `.npz` with arrays
`mod__<name>` (and optional `kind__<name>`, `label`, `group`, `coords`), or a folder of `.h5ad`
files sharing cell barcodes (one modality per file).
"""

from __future__ import annotations

import io
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .utils import data_cache

KINDS = ("rna_counts", "atac_counts", "numeric", "image", "text")

# ROCOv2 imaging-modality concepts (curated modality CUIs from the ROCOv2 paper)
ROCO_MODALITY_CUIS = {"C1306645": "X-ray", "C0040405": "CT", "C0024485": "MRI", "C0041618": "Ultrasound",
                      "C0002978": "Angiography", "C0032743": "PET", "C1699633": "PET/CT"}

PBMC_H5 = "pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5"
PBMC_URL = f"https://cf.10xgenomics.com/samples/cell-arc/2.0.0/pbmc_granulocyte_sorted_10k/{PBMC_H5}"
GLUE_RNA_URL = "https://download.gao-lab.org/GLUE/dataset/10x-Multiome-Pbmc10k-RNA.h5ad"
ROCO_REPO = "eltorio/ROCOv2-radiology"
ROCO_SHARDS = {"train": [f"train-0000{i}-of-00027" for i in range(3)],
               "val": ["validation-00000-of-00006"], "test": ["test-00000-of-00006"]}


@dataclass
class Modality:
    name: str
    kind: str              # one of KINDS
    X: Any                 # csr counts | ndarray | list[bytes] (JPEG images) | list[str] (texts)
    feature_names: list[str] | None = None
    feature_meta: pd.DataFrame | None = None   # per-feature annotations, e.g. genomic `interval` (chr:start-end)

    @property
    def n(self) -> int:
        return self.X.shape[0] if hasattr(self.X, "shape") else len(self.X)


@dataclass
class Dataset:
    name: str
    modalities: dict[str, Modality]
    obs: pd.DataFrame                     # one row per sample; index = sample id
    split: np.ndarray                     # 'train' | 'val' | 'test'
    label: str | None = None              # obs column used as labels (supervision + evaluation)
    group: str | None = None              # obs column with 'foreground'/'background'
    coords: np.ndarray | None = None      # spatial coordinates (n x 2), if any
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.obs)

    def labels(self) -> np.ndarray | None:
        return None if self.label is None else self.obs[self.label].astype(str).to_numpy()

    def idx(self, split: str) -> np.ndarray:
        return np.where(self.split == split)[0]

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> "Dataset":
        with open(path, "rb") as fh:
            return pickle.load(fh)


# ================================================================ splits

def stratified_split(labels: np.ndarray | None, n: int, seed: int, frac=(0.8, 0.1, 0.1)) -> np.ndarray:
    """Seeded split, stratified on labels when given (classes with < 10 samples go to train)."""
    rng = np.random.default_rng(seed)
    split = np.empty(n, dtype=object)
    groups = [np.arange(n)] if labels is None else [np.where(labels == c)[0] for c in np.unique(labels)]
    for g in groups:
        g = rng.permutation(g)
        if len(g) < 10:
            split[g] = "train"
            continue
        a, b = int(round(frac[0] * len(g))), int(round((frac[0] + frac[1]) * len(g)))
        split[g[:a]], split[g[a:b]], split[g[b:]] = "train", "val", "test"
    return split.astype(str)


# ================================================================ built-ins

def _download(url: str, dst: Path) -> Path:
    if not dst.exists():
        import urllib.request

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
    return dst


def load_pbmc_multiome(seed: int, home: str | None = None, min_peak_frac: float = 0.01, **_) -> Dataset:
    """10x Multiome PBMC 10k: raw RNA and ATAC counts; cell types from GLUE's annotated RNA file
    (cells without an annotation are dropped). Peaks open in < `min_peak_frac` of cells are removed."""
    import anndata as ad
    import scanpy as sc

    cache = data_cache(home) / "pbmc"
    adata = sc.read_10x_h5(_download(PBMC_URL, cache / PBMC_H5), gex_only=False)
    adata.var_names_make_unique()
    ft = adata.var["feature_types"].astype(str).to_numpy()
    labels_src = "none"
    obs = pd.DataFrame(index=adata.obs_names.astype(str))
    try:
        glue = ad.read_h5ad(_download(GLUE_RNA_URL, cache / "glue_rna.h5ad"), backed="r")
        col = next((c for c in ("cell_type", "celltype", "cell_types") if c in glue.obs.columns), None)
        if col:
            ct = glue.obs[col].astype(str)
            ct.index = ct.index.astype(str)
            obs["cell_type"] = ct.reindex(obs.index)
            labels_src = f"GLUE preprocessed RNA h5ad, obs['{col}'] (joined by barcode)"
    except Exception as e:  # labels are optional; record why they are missing
        labels_src = f"unavailable ({type(e).__name__}: {e})"
    keep = obs["cell_type"].notna().to_numpy() if "cell_type" in obs else np.ones(len(obs), bool)
    obs = obs.loc[keep]
    rna = sp.csr_matrix(adata.X[keep][:, ft == "Gene Expression"], dtype=np.float32)
    atac = sp.csr_matrix(adata.X[keep][:, ft == "Peaks"], dtype=np.float32)
    open_frac = np.asarray((atac > 0).mean(axis=0)).ravel()
    peaks = open_frac >= min_peak_frac
    atac = atac[:, peaks]
    labels = obs["cell_type"].astype(str).to_numpy() if "cell_type" in obs else None
    intervals = _h5_intervals(cache / PBMC_H5)
    gmeta = pd.DataFrame({"interval": intervals[ft == "Gene Expression"]},
                         index=adata.var_names[ft == "Gene Expression"])
    pmeta = pd.DataFrame({"interval": intervals[ft == "Peaks"][peaks]},
                         index=np.asarray(adata.var_names[ft == "Peaks"])[peaks])
    return Dataset(
        name="pbmc_multiome",
        modalities={"rna": Modality("rna", "rna_counts", rna, list(gmeta.index), gmeta),
                    "atac": Modality("atac", "atac_counts", atac, list(pmeta.index), pmeta)},
        obs=obs, split=stratified_split(labels, len(obs), seed),
        label="cell_type" if labels is not None else None,
        meta={"source": PBMC_URL, "labels_source": labels_src, "atac_peak_filter":
              f"peaks open in >= {min_peak_frac:.0%} of cells ({int(peaks.sum())} of {len(peaks)})",
              "cells_dropped_without_label": int((~keep).sum())})


def _h5_intervals(path: Path) -> np.ndarray:
    """Genomic interval string per feature (genes: gene body, peaks: peak), in file order."""
    import h5py

    with h5py.File(path, "r") as f:
        return np.array([v.decode() for v in f["matrix/features/interval"][:]], dtype=object)


def _resize_jpeg(raw: bytes, side: int = 256) -> bytes:
    from PIL import Image

    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def load_roco(seed: int, home: str | None = None, n_train: int = 6000, n_val: int = 800, n_test: int = 1000,
              **_) -> Dataset:
    """ROCOv2 subset from the Hugging Face parquet shards (official splits). Images are re-encoded as
    256-px JPEG; the label is the imaging modality from the curated modality CUIs (samples with none
    or several are dropped)."""
    import pyarrow.parquet as pq

    cache = data_cache(home) / "roco"
    cache.mkdir(parents=True, exist_ok=True)
    subset_file = cache / f"roco_subset_{n_train}_{n_val}_{n_test}.pkl"
    if subset_file.exists():
        with open(subset_file, "rb") as fh:
            rows = pickle.load(fh)
    else:
        from huggingface_hub import hf_hub_download

        rows = []
        for split, shards in ROCO_SHARDS.items():
            want = {"train": n_train, "val": n_val, "test": n_test}[split]
            got = 0
            for s in shards:
                f = cache / f"{s}.parquet"
                if not f.exists():
                    f = Path(hf_hub_download(ROCO_REPO, f"data/{s}.parquet", repo_type="dataset",
                                             local_dir=str(cache.parent / "roco_hf")))
                t = pq.read_table(f).to_pandas()
                for _, r in t.iterrows():
                    mods = {ROCO_MODALITY_CUIS[c] for c in (r["cui"] if r["cui"] is not None else [])
                            if c in ROCO_MODALITY_CUIS}
                    if len(mods) != 1 or not isinstance(r["caption"], str) or not r["caption"].strip():
                        continue
                    img = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
                    rows.append({"id": r["image_id"], "split": split, "modality": mods.pop(),
                                 "caption": r["caption"].strip(), "cuis": list(r["cui"]),
                                 "image": _resize_jpeg(img)})
                    got += 1
                    if got >= want:
                        break
                if got >= want:
                    break
        with open(subset_file, "wb") as fh:
            pickle.dump(rows, fh, protocol=pickle.HIGHEST_PROTOCOL)
    obs = pd.DataFrame({"imaging_modality": [r["modality"] for r in rows],
                        "cuis": [";".join(r["cuis"]) for r in rows]}, index=[r["id"] for r in rows])
    return Dataset(
        name="roco",
        modalities={"image": Modality("image", "image", [r["image"] for r in rows]),
                    "text": Modality("text", "text", [r["caption"] for r in rows])},
        obs=obs, split=np.array([r["split"] for r in rows]), label="imaging_modality",
        meta={"source": f"huggingface.co/datasets/{ROCO_REPO} (shards {ROCO_SHARDS})",
              "labels_source": "imaging modality from the curated ROCOv2 modality CUIs",
              "pretraining_overlap": "BiomedCLIP was pretrained on PMC-15M figure-caption pairs; ROCOv2 is built "
                                     "from PMC figures, so some pairs may have been seen in pretraining",
              "subset": {"train": n_train, "val": n_val, "test": n_test}})


def make_synthetic(seed: int, n: int = 600, p1: int = 40, p2: int = 30, k: int = 3, **_) -> Dataset:
    """Two numeric modalities driven by a shared latent class structure, plus a foreground-specific
    signal (group column), and 2-D coordinates. Used by tests and as a sanity-check dataset."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    centers = rng.normal(0, 2.5, (k, 4))
    z = centers[y] + rng.normal(0, 0.6, (n, 4))
    group = np.where(rng.random(n) < 0.5, "foreground", "background")
    t = rng.normal(0, 1.5, (n, 1)) * (group == "foreground")[:, None]  # foreground-only factor
    x1 = z @ rng.normal(0, 1, (4, p1)) + t @ rng.normal(0, 1, (1, p1)) + rng.normal(0, 3.0, (n, p1))
    x2 = np.tanh(z @ rng.normal(0, 0.6, (4, p2))) * 3 + rng.normal(0, 0.8, (n, p2))
    obs = pd.DataFrame({"label": [f"c{i}" for i in y], "group": group}, index=[f"s{i}" for i in range(n)])
    return Dataset(name="synthetic",
                   modalities={"m1": Modality("m1", "numeric", x1.astype(np.float32)),
                               "m2": Modality("m2", "numeric", x2.astype(np.float32))},
                   obs=obs, split=stratified_split(obs["label"].to_numpy(), n, seed), label="label",
                   group="group", coords=(z[:, :2] + rng.normal(0, 0.3, (n, 2))).astype(np.float32),
                   meta={"source": "synthetic (bioagent.data.make_synthetic)"})


# ================================================================ files

def _guess_kind(X) -> str:
    if sp.issparse(X) or (np.issubdtype(np.asarray(X).dtype, np.number) and np.all(np.mod(X, 1) == 0)
                          and np.min(X) >= 0):
        return "rna_counts"
    return "numeric"


def load_npz(path: Path, seed: int, **_) -> Dataset:
    d = np.load(path, allow_pickle=True)
    mods = {}
    for key in d.files:
        if key.startswith("mod__"):
            name = key[5:]
            X = d[key]
            kind = str(d[f"kind__{name}"]) if f"kind__{name}" in d.files else _guess_kind(X)
            mods[name] = Modality(name, kind, list(X) if kind in ("image", "text") else X)
    if not mods:
        raise ValueError(f"{path}: need at least one array named mod__<name>")
    n = next(iter(mods.values())).n
    obs = pd.DataFrame(index=[f"s{i}" for i in range(n)])
    label = group = None
    if "label" in d.files:
        obs["label"], label = d["label"].astype(str), "label"
    if "group" in d.files:
        obs["group"], group = d["group"].astype(str), "group"
    split = d["split"].astype(str) if "split" in d.files else stratified_split(
        obs["label"].to_numpy() if label else None, n, seed)
    return Dataset(path.stem, mods, obs, split, label, group, d["coords"] if "coords" in d.files else None,
                   {"source": str(path)})


def load_h5ad_folder(path: Path, seed: int, **_) -> Dataset:
    import anndata as ad

    files = sorted(path.glob("*.h5ad"))
    if not files:
        raise ValueError(f"{path}: no .h5ad files (one per modality)")
    ads = {f.stem: ad.read_h5ad(f) for f in files}
    common = sorted(set.intersection(*(set(a.obs_names) for a in ads.values())))
    if not common:
        raise ValueError("the .h5ad files share no sample names (obs_names)")
    mods, obs = {}, None
    for name, a in ads.items():
        a = a[common]
        X = a.layers["counts"] if "counts" in a.layers else a.X
        kind = "atac_counts" if "atac" in name.lower() or "peak" in name.lower() else _guess_kind(X)
        mods[name] = Modality(name, kind, sp.csr_matrix(X) if sp.issparse(X) else np.asarray(X),
                              list(a.var_names), a.var[["interval"]].copy() if "interval" in a.var.columns else None)
        if obs is None:
            obs = a.obs.copy()
    label = next((c for c in ("cell_type", "celltype", "label") if c in obs.columns), None)
    group = "group" if "group" in obs.columns else None
    coords = None
    for a in ads.values():
        if "spatial" in a.obsm:
            coords = np.asarray(a[common].obsm["spatial"])[:, :2]
    return Dataset(path.name, mods, obs, stratified_split(obs[label].astype(str).to_numpy() if label else None,
                                                          len(obs), seed), label, group, coords,
                   {"source": str(path)})


def _anndata_modality(name: str, a) -> Modality:
    """One modality from an AnnData object: raw counts from layers['counts'] when present."""
    X = a.layers["counts"] if "counts" in a.layers else a.X
    low = name.lower()
    kind = "atac_counts" if ("atac" in low or "peak" in low) else _guess_kind(
        X[:200].toarray() if sp.issparse(X) else np.asarray(X[:200]))
    meta = a.var[["interval"]].copy() if "interval" in a.var.columns else None
    return Modality(name, kind, sp.csr_matrix(X, dtype=np.float32) if sp.issparse(X) else np.asarray(X),
                    list(a.var_names), meta)


def _finish(name: str, mods: dict, obs: pd.DataFrame, seed: int, source: str, coords=None) -> Dataset:
    """Common tail of the file loaders: detect label / batch columns and make the split."""
    label = next((c for c in ("cell_type", "celltype", "label", "labels") if c in obs.columns), None)
    batch = next((c for c in ("batch", "donor", "sample") if c in obs.columns), None)
    split = stratified_split(obs[label].astype(str).to_numpy() if label else None, len(obs), seed)
    meta = {"source": source}
    if batch:
        meta["batch_column"] = batch
    return Dataset(name, mods, obs, split, label, "group" if "group" in obs.columns else None, coords, meta)


def load_h5mu(path: Path, seed: int, **_) -> Dataset:
    """MuData file: one modality per `mod` entry, restricted to samples present in all of them."""
    import mudata as md

    mdata = md.read_h5mu(path)
    common = sorted(set.intersection(*(set(m.obs_names) for m in mdata.mod.values())))
    mods = {k: _anndata_modality(k, m[common]) for k, m in mdata.mod.items()}
    first = next(iter(mdata.mod.values()))
    obs = mdata.obs.loc[common].copy() if len(mdata.obs.columns) else first[common].obs.copy()
    return _finish(path.stem, mods, obs, seed, str(path))


def load_h5ad_file(path: Path, seed: int, **_) -> Dataset:
    """Single .h5ad file: one modality (raw counts from layers['counts'] when present)."""
    import anndata as ad

    a = ad.read_h5ad(path)
    coords = np.asarray(a.obsm["spatial"])[:, :2] if "spatial" in a.obsm else None
    m = _anndata_modality(path.stem, a)
    m.name = "rna" if m.kind == "rna_counts" else "x"
    return _finish(path.stem, {m.name: m}, a.obs.copy(), seed, str(path), coords)


def load_10x_h5(path: Path, seed: int, **_) -> Dataset:
    """10x Genomics filtered feature-barcode .h5: one modality per feature type (RNA, ATAC, ADT)."""
    import scanpy as sc

    a = sc.read_10x_h5(path, gex_only=False)
    a.var_names_make_unique()
    ft = a.var["feature_types"].astype(str).to_numpy()
    intervals = _h5_intervals(path)
    kinds = {"Gene Expression": ("rna", "rna_counts"), "Peaks": ("atac", "atac_counts"),
             "Antibody Capture": ("adt", "numeric")}
    mods = {}
    for t, (nm, kind) in kinds.items():
        sel = ft == t
        if sel.any():
            meta = pd.DataFrame({"interval": intervals[sel]}, index=a.var_names[sel])
            mods[nm] = Modality(nm, kind, sp.csr_matrix(a.X[:, sel], dtype=np.float32), list(a.var_names[sel]), meta)
    return _finish(path.stem, mods, pd.DataFrame(index=a.obs_names.astype(str)), seed, str(path))


def load_table(path: Path, seed: int, **_) -> Dataset:
    """CSV/TSV/parquet table: numeric columns form one `numeric` modality; free-text columns (mean
    length > 5 words) become `text` modalities; other columns stay in obs (label candidates)."""
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, sep=None, engine="python")
    num = df.select_dtypes("number")
    rest = df.drop(columns=num.columns)
    mods = {}
    if num.shape[1]:
        mods["tabular"] = Modality("tabular", "numeric", num.to_numpy(np.float32), list(num.columns))
    for c in list(rest.columns):
        if rest[c].astype(str).str.split().str.len().mean() > 5:
            mods[str(c)] = Modality(str(c), "text", rest[c].astype(str).tolist())
            rest = rest.drop(columns=c)
    if not mods:
        raise ValueError(f"{path}: no numeric or text columns")
    rest.index = [f"s{i}" for i in range(len(df))]
    return _finish(path.stem, mods, rest, seed, str(path))


def load_image_folder(path: Path, seed: int, **_) -> Dataset:
    """Folder of images plus an optional `captions.csv` (columns: file, caption[, label]); without
    it, sub-folder names become labels."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    cap = path / "captions.csv"
    if cap.exists():
        t = pd.read_csv(cap)
        files = [path / f for f in t["file"]]
    else:
        files = sorted(f for f in path.rglob("*") if f.suffix.lower() in exts)
        t = pd.DataFrame({"file": [str(f.relative_to(path)) for f in files]})
        if any(f.parent != path for f in files):
            t["label"] = [f.parent.name for f in files]
    if not files:
        raise ValueError(f"{path}: no images found")
    mods = {"image": Modality("image", "image", [_resize_jpeg(f.read_bytes()) for f in files])}
    if "caption" in t.columns:
        mods["text"] = Modality("text", "text", t["caption"].astype(str).tolist())
    obs = t.drop(columns=[c for c in ("file", "caption") if c in t.columns])
    obs.index = [str(f) for f in t["file"]]
    return _finish(path.name, mods, obs, seed, str(path))


BUILTINS = {"pbmc_multiome": load_pbmc_multiome, "roco": load_roco, "synthetic": make_synthetic}
SUFFIX_LOADERS = {".npz": load_npz, ".h5mu": load_h5mu, ".h5ad": load_h5ad_file, ".h5": load_10x_h5,
                  ".csv": load_table, ".tsv": load_table, ".parquet": load_table}


def load_dataset(data: str, seed: int = 0, home: str | None = None, label: str | None = None,
                 group: str | None = None) -> Dataset:
    if data in BUILTINS:
        ds = BUILTINS[data](seed=seed, home=home)
    else:
        p = Path(data)
        if p.is_dir():
            ds = load_h5ad_folder(p, seed) if any(p.glob("*.h5ad")) else load_image_folder(p, seed)
        elif p.suffix.lower() in SUFFIX_LOADERS:
            ds = SUFFIX_LOADERS[p.suffix.lower()](p, seed)
        else:
            raise ValueError(f"unknown dataset {data!r}: use a built-in name ({', '.join(BUILTINS)}), a file "
                             f"({', '.join(SUFFIX_LOADERS)}), a folder of .h5ad files or a folder of images; "
                             "otherwise write a loader adapter (custom code with purpose 'adapter')")
    if label == "none":
        ds.label = None
    elif label:
        if label not in ds.obs:
            raise ValueError(f"label column {label!r} not in {list(ds.obs.columns)}")
        ds.label = label
    if group:
        if group not in ds.obs:
            raise ValueError(f"group column {group!r} not in {list(ds.obs.columns)}")
        ds.group = group
    return ds


# ================================================================ profile

def profile_dataset(ds: Dataset) -> dict:
    """Facts the agent plans from: modality kinds and sizes, sparsity, labels, groups, coordinates."""
    prof: dict[str, Any] = {"dataset": ds.name, "n_samples": ds.n, "paired": True,
                            "split_sizes": {s: int((ds.split == s).sum()) for s in ("train", "val", "test")},
                            "modalities": {}, "meta": ds.meta}
    for name, m in ds.modalities.items():
        d: dict[str, Any] = {"kind": m.kind}
        if m.kind in ("rna_counts", "atac_counts", "numeric"):
            X = m.X
            d["n_features"] = int(X.shape[1])
            if sp.issparse(X):
                d["fraction_zero"] = round(1 - X.nnz / (X.shape[0] * X.shape[1]), 4)
                lib = np.asarray(X.sum(1)).ravel()
            else:
                d["fraction_zero"] = round(float((X == 0).mean()), 4)
                lib = X.sum(1)
            if m.kind != "numeric":
                d["counts_per_sample_median"] = float(np.median(lib))
                d["counts_per_sample_q05_q95"] = [float(np.quantile(lib, 0.05)), float(np.quantile(lib, 0.95))]
        elif m.kind == "image":
            from PIL import Image

            sizes = [Image.open(io.BytesIO(b)).size for b in m.X[:50]]
            d["n_images"] = m.n
            d["example_sizes_wh"] = sizes[:3]
        elif m.kind == "text":
            lens = np.array([len(t.split()) for t in m.X])
            d["n_texts"] = m.n
            d["words_median"] = float(np.median(lens))
            d["words_q95"] = float(np.quantile(lens, 0.95))
            d["examples"] = [t[:160] for t in m.X[:3]]
        prof["modalities"][name] = d
    y = ds.labels()
    prof["labeled"] = y is not None
    if y is not None:
        tr = y[ds.split == "train"]
        vals, cnt = np.unique(tr, return_counts=True)
        prof["label_column"] = ds.label
        prof["n_classes"] = int(len(vals))
        prof["class_counts_train"] = {str(v): int(c) for v, c in sorted(zip(vals, cnt), key=lambda t: -t[1])}
        prof["imbalance_ratio_max_over_min"] = round(float(cnt.max() / cnt.min()), 2)
    prof["other_obs_columns"] = [c for c in ds.obs.columns if c not in (ds.label, ds.group)]
    prof["has_foreground_background"] = ds.group is not None
    if ds.group:
        prof["group_counts"] = ds.obs[ds.group].value_counts().to_dict()
    prof["has_coordinates"] = ds.coords is not None
    return prof
