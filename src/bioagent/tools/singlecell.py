"""Single-cell tools (RNA + ATAC counts, e.g. 10x Multiome): QC, normalization, PCA, TF-IDF/LSI,
fusion (concatenation, WNN), markers, marker-panel annotation, peak-gene links, graph comparison
and a label audit.

Conventions: `counts` artifacts carry `meta['kind']` (`rna_counts` / `atac_counts`), `feature_names`
and optionally `feature_meta['interval']` (`chr:start-end`). Marker panels live in
`bioagent/resources/<panel>_markers.yaml` (see `pbmc_markers.yaml` for the format).
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..core import Artifact, ToolContext, ToolError, ToolResult, tool
from .common import knn_connectivities, leiden_labels

RES_DIR = Path(__file__).resolve().parent.parent / "resources"
UNASSIGNED = "unassigned"


# ================================================================ helpers

def _r4(x) -> float:
    return round(float(x), 4)


def _csr(a: Artifact) -> sp.csr_matrix:
    """Counts artifact payload as float32 CSR."""
    X = a.data
    return sp.csr_matrix(X, dtype=np.float32) if not (sp.isspmatrix_csr(X) and X.dtype == np.float32) else X


def _kind(a: Artifact) -> str:
    return str(a.meta.get("kind", ""))


def _feature_names(a: Artifact) -> np.ndarray:
    fn = a.meta.get("feature_names")
    p = a.data.shape[1]
    return np.asarray(fn, dtype=object) if fn is not None and len(fn) == p else np.array(
        [f"f{i}" for i in range(p)], dtype=object)


def _lognorm(X: sp.csr_matrix, target: float = 1e4) -> sp.csr_matrix:
    """Library-size normalization to `target` counts per cell, then log1p (sparse in, sparse out)."""
    lib = np.asarray(X.sum(1)).ravel()
    lib[lib == 0] = 1
    Y = sp.csr_matrix(sp.diags((target / lib).astype(np.float32)) @ X, dtype=np.float32)
    Y.data = np.log1p(Y.data)
    return Y


def _single_sample(ctx: ToolContext) -> bool:
    """True when the dataset has no batch/donor column with more than one level."""
    col = ctx.ds.meta.get("batch_column")
    return not (col and col in ctx.ds.obs and ctx.ds.obs[col].nunique() > 1)


def _savefig(ctx: ToolContext, fig, name: str) -> str:
    import matplotlib.pyplot as plt

    p = ctx.figure(name)
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return ctx.rel(p)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


_IV = re.compile(r"^(?P<chr>[^:]+):(?P<s>\d+)-(?P<e>\d+)$")


def _intervals(a: Artifact) -> pd.DataFrame:
    """Parse `feature_meta['interval']` (`chr:start-end`) into chrom/start/end; unparsable rows get
    chrom '' (excluded from genomic analyses)."""
    fm = a.meta.get("feature_meta")
    if fm is None or "interval" not in getattr(fm, "columns", []):
        raise ToolError("counts artifact has no feature_meta['interval'] (chr:start-end); genomic "
                        "coordinates are required for peak-gene links")
    chrom, s, e = [], [], []
    for v in fm["interval"].astype(str).to_numpy():
        m = _IV.match(v.strip())
        if m:
            chrom.append(m["chr"]), s.append(int(m["s"])), e.append(int(m["e"]))
        else:
            chrom.append(""), s.append(-1), e.append(-1)
    return pd.DataFrame({"chrom": chrom, "start": s, "end": e})


def _zcols(M: np.ndarray) -> np.ndarray:
    """Column-standardize (population sd); constant columns become 0."""
    M = np.asarray(M, np.float64)
    sd = M.std(0)
    sd[sd == 0] = np.inf
    return (M - M.mean(0)) / sd


# ---------------------------------------------------------------- marker panels

def load_panel(panel: str = "pbmc") -> list[dict]:
    """Marker panel types (name, parent, markers, aliases), from `resources/<panel>_markers.yaml` or a
    YAML file path with the same format."""
    import yaml

    p = Path(panel)
    if not p.suffix:
        p = RES_DIR / f"{panel}_markers.yaml"
    if not p.exists():
        avail = sorted(f.name.replace("_markers.yaml", "") for f in RES_DIR.glob("*_markers.yaml"))
        raise ToolError(f"marker panel {panel!r} not found; bundled panels: {avail} (or pass a YAML path)")
    types = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("types", [])
    names = {t["name"] for t in types}
    for t in types:
        t.setdefault("parent", None)
        t.setdefault("aliases", [])
        if t["parent"] is not None and t["parent"] not in names:
            raise ToolError(f"panel {panel}: parent {t['parent']!r} of {t['name']!r} is not a type")
    return types


def _tokens(s: str) -> frozenset:
    return frozenset(t for t in re.split(r"[^0-9a-z+]+", str(s).lower()) if t)


def harmonize_name(label: str, types: list[dict]) -> str | None:
    """Map a free-text cell-type name onto a panel type: every token of an alias (or of the type name)
    must occur among the label's tokens; the longest matching alias wins, ties go to the deeper type.
    Returns None when nothing matches."""
    lt = _tokens(label)
    if not lt:
        return None
    depth = _depths(types)
    best, key = None, (-1, -1)
    for t in types:
        for al in [t["name"], *t["aliases"]]:
            at = _tokens(al)
            if at and at <= lt and (len(at), depth[t["name"]]) > key:
                best, key = t["name"], (len(at), depth[t["name"]])
    return best


def _depths(types: list[dict]) -> dict[str, int]:
    par = {t["name"]: t["parent"] for t in types}
    out = {}
    for n in par:
        d, x = 0, n
        while par.get(x):
            d, x = d + 1, par[x]
        out[n] = d
    return out


def _root(name: str, types: list[dict]) -> str:
    par = {t["name"]: t["parent"] for t in types}
    while par.get(name):
        name = par[name]
    return name


def _ancestors(name: str, types: list[dict]) -> list[str]:
    par = {t["name"]: t["parent"] for t in types}
    out = []
    while par.get(name):
        name = par[name]
        out.append(name)
    return out


def panel_scores(X_log: sp.csr_matrix, genes: np.ndarray, types: list[dict], seed: int,
                 min_genes: int = 2) -> tuple[pd.DataFrame, dict]:
    """scanpy `score_genes` per panel type on log-normalized expression (all cells). Types with fewer
    than `min_genes` panel genes present are skipped. Returns (cells x types scores, genes used)."""
    import anndata as ad
    import scanpy as sc

    # keep genes detected in at least a few cells: control-gene binning is then cheaper and stabler
    det = np.asarray((X_log > 0).sum(0)).ravel() >= 3
    names = pd.Index(genes[det].astype(str))
    keep_u = ~names.duplicated()
    a = ad.AnnData(X_log[:, np.where(det)[0][keep_u]], var=pd.DataFrame(index=names[keep_u]))
    present = set(a.var_names)
    scores, used = {}, {}
    for t in types:
        g = [x for x in t["markers"] if x in present]
        if len(g) < min_genes:
            continue
        sc.tl.score_genes(a, g, score_name="_s", random_state=seed, ctrl_size=min(50, max(10, a.n_vars // 100)))
        scores[t["name"]] = a.obs["_s"].to_numpy(np.float64)
        used[t["name"]] = g
    return pd.DataFrame(scores), used


def assign_tree(S: pd.DataFrame, types: list[dict], min_margin: float, min_score: float
                ) -> tuple[str, str, float, float, str]:
    """Descend the panel tree on one score row S (Series over types): at each level pick the best
    sibling; stop at the current type when the margin to the runner-up is below `min_margin` or the
    best score is below `min_score`. Returns (label, path, best_score, margin_at_decision, runner_up)."""
    kids: dict = {}
    for t in types:
        if t["name"] in S.index:
            kids.setdefault(t["parent"], []).append(t["name"])
    node, path, best_s, margin, runner = None, [], np.nan, np.nan, ""
    while kids.get(node):
        cand = sorted(kids[node], key=lambda n: -S[n])
        b = S[cand[0]]
        m = b - S[cand[1]] if len(cand) > 1 else np.inf
        if b < min_score or m < min_margin:
            if node is None:   # undecided between lineages: abstain
                return UNASSIGNED, "", float(b), float(m), cand[1] if len(cand) > 1 else ""
            break
        node, best_s, margin = cand[0], float(b), float(m)
        runner = cand[1] if len(cand) > 1 else ""
        path.append(node)
    return node, " > ".join(path), best_s, margin, runner


# ================================================================ QC

@tool("qc_metrics")
def qc_metrics(ctx: ToolContext, inputs: dict, nmads: float = 5.0, **_) -> ToolResult:
    a = inputs["counts"]
    X = _csr(a)
    kind = _kind(a)
    total = np.asarray(X.sum(1)).ravel()
    nfeat = np.asarray((X > 0).sum(1)).ravel()
    tab = pd.DataFrame({"total_counts": total, "n_features": nfeat}, index=ctx.ds.obs.index)
    # robust z of each metric: log scale for counts (two-sided), mito fraction upper tail only
    zs = {}

    def robz(v):
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med))
        return (v - med) / (mad if mad > 0 else (np.std(v) or 1.0))

    zs["low_or_high_counts"] = np.abs(robz(np.log1p(total)))
    zs["low_or_high_features"] = np.abs(robz(np.log1p(nfeat)))
    fn = _feature_names(a)
    mt = np.array([str(f).upper().startswith("MT-") for f in fn])
    notes = []
    if kind != "atac_counts" and mt.any():
        mito = np.asarray(X[:, np.where(mt)[0]].sum(1)).ravel() / np.maximum(total, 1)
        tab["mito_frac"] = mito
        zs["high_mito"] = np.maximum(robz(mito), 0)
    elif kind != "atac_counts":
        notes.append("no MT- genes found: mitochondrial fraction not computed")
    Z = pd.DataFrame(zs, index=tab.index)
    score = Z.max(1).to_numpy()
    out = score > nmads
    tab["outlier_score"] = score
    tab["is_outlier"] = out
    tab["outlier_reason"] = np.where(out, Z.idxmax(1).to_numpy(), "")
    notes.append(f"QC flags only (> {nmads:g} MADs); no cells were removed")
    metrics = {"median_total_counts": _r4(np.median(total)), "median_n_features": _r4(np.median(nfeat)),
               "n_outliers": int(out.sum()), "frac_outliers": _r4(out.mean())}
    if "mito_frac" in tab:
        metrics["median_mito_frac"] = _r4(np.median(tab["mito_frac"]))

    # figure: one histogram per metric with the MAD thresholds
    plt = _plt()
    cols = [c for c in ("total_counts", "n_features", "mito_frac") if c in tab]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.2))
    for ax, c in zip(np.atleast_1d(axes), cols):
        v = tab[c].to_numpy()
        logx = c != "mito_frac"
        vv = np.log10(v + 1) if logx else v
        ax.hist(vv, bins=60, color="#4C72B0")
        if logx:
            lv = np.log1p(v)
            med, mad = np.median(lv), 1.4826 * np.median(np.abs(lv - np.median(lv)))
            for t in (med - nmads * mad, med + nmads * mad):
                ax.axvline(np.log10(np.expm1(t) + 1), color="crimson", ls="--", lw=1)
        else:
            med, mad = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
            ax.axvline(med + nmads * mad, color="crimson", ls="--", lw=1)
        ax.set_xlabel(f"log10({c} + 1)" if logx else c)
        ax.set_ylabel("cells")
    fig.suptitle(f"{a.meta.get('modality', '')} QC: {int(out.sum())} outliers flagged ({nmads:g} MADs)")
    fig.tight_layout()
    figs = [_savefig(ctx, fig, "qc_hist")]
    return ToolResult(
        outputs={"scores": Artifact("scores", score, {"direction": "higher = more atypical (robust z, max over QC metrics)",
                                                       "modality": a.meta.get("modality")}),
                 "table": Artifact("table", tab, {"description": "per-cell QC metrics and MAD outlier flags"})},
        metrics=metrics, figures=figs, notes=notes,
        tables={"outlier_reasons": tab.loc[out, "outlier_reason"].value_counts().to_dict()})


# ================================================================ preprocessing / representations

@tool("normalize_hvg")
def normalize_hvg(ctx: ToolContext, inputs: dict, n_hvg: int = 2000, scale: bool = True, **_) -> ToolResult:
    import anndata as ad
    import scanpy as sc

    a = inputs["counts"]
    if _kind(a) == "atac_counts":
        raise ToolError("normalize_hvg is for RNA counts; use tfidf_lsi for ATAC peaks")
    X = _csr(a)
    tr = ctx.train_idx
    fn = _feature_names(a)
    notes = []
    n_hvg = int(min(n_hvg, X.shape[1]))
    # Seurat v3 HVGs on raw counts of training cells (scanpy, loess via scikit-misc)
    try:
        at = ad.AnnData(X[tr], var=pd.DataFrame(index=pd.Index(fn.astype(str)).astype(str)))
        at.var_names_make_unique()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc.pp.highly_variable_genes(at, flavor="seurat_v3", n_top_genes=n_hvg)
        hv = np.where(at.var["highly_variable"].to_numpy())[0]
    except Exception as e:  # loess can fail on degenerate inputs; fall back to the binned-trend variant
        from ..features import select_hvg

        hv = select_hvg(X, n_hvg, tr)
        notes.append(f"seurat_v3 HVG failed ({type(e).__name__}); used binned-trend variance ranking")
    Y = _lognorm(X)[:, hv]
    steps = ["normalize_total(1e4)", "log1p", f"hvg_seurat_v3({len(hv)}, train)"]
    if scale:
        D = Y.toarray()
        mu = D[tr].mean(0)
        sd = D[tr].std(0)
        sd[sd == 0] = 1
        D = np.clip((D - mu) / sd, -10, 10).astype(np.float32)
        steps.append("zscore(train), clip 10")
        out = D
    else:
        out = Y
    meta = {"modality": a.meta.get("modality"), "source_kind": _kind(a), "feature_names": list(fn[hv]),
            "steps": steps}
    return ToolResult(outputs={"matrix": Artifact("matrix", out, meta)},
                      metrics={"n_hvg": int(len(hv)), "n_genes_input": int(X.shape[1])}, notes=notes)


@tool("pca")
def pca(ctx: ToolContext, inputs: dict, n_comps: int = 50, **_) -> ToolResult:
    a = inputs["matrix"]
    X = a.data
    tr = ctx.train_idx
    n, p = X.shape
    nc = int(min(n_comps, p - 1, len(tr) - 1))
    if nc < 2:
        raise ToolError("pca needs at least 3 features and 3 training samples")
    if sp.issparse(X) and n * p > 2e8:
        # large sparse input: scanpy PCA with implicit centering, then project all rows
        import anndata as ad
        import scanpy as sc

        Xs = sp.csr_matrix(X, dtype=np.float32)
        at = ad.AnnData(Xs[tr])
        sc.pp.pca(at, n_comps=nc, random_state=ctx.seed)
        V = at.varm["PCs"]
        mu = np.asarray(Xs[tr].mean(0)).ravel()
        Z = np.asarray(Xs @ V) - mu @ V
        evr = float(np.sum(at.uns["pca"]["variance_ratio"]))
    else:
        from sklearn.decomposition import PCA

        D = X.toarray() if sp.issparse(X) else np.asarray(X)
        D = D.astype(np.float32)
        m = PCA(n_components=nc, svd_solver="randomized" if min(n, p) > 500 else "full",
                random_state=ctx.seed).fit(D[tr])
        Z = m.transform(D)
        evr = float(m.explained_variance_ratio_.sum())
    meta = {"modality": a.meta.get("modality"), "method": "pca", "n_comps": nc}
    return ToolResult(outputs={"embedding": Artifact("embedding", Z.astype(np.float32), meta)},
                      metrics={"n_comps": nc, "explained_variance_ratio_sum": _r4(evr)})


@tool("tfidf_lsi")
def tfidf_lsi(ctx: ToolContext, inputs: dict, n_peaks: int = 50000, n_comps: int = 50,
              drop_first: str = "auto", drop_depth_r: float = 0.9, scale_components: bool = True,
              **_) -> ToolResult:
    from sklearn.decomposition import TruncatedSVD

    a = inputs["counts"]
    if _kind(a) == "rna_counts":
        raise ToolError("tfidf_lsi is for ATAC peak counts; use normalize_hvg + pca for RNA")
    X = _csr(a)
    tr = ctx.train_idx
    B = (X > 0).astype(np.float32)
    depth = np.log1p(np.asarray(B.sum(1)).ravel())   # log number of open peaks per cell
    # most frequently open peaks among training cells
    freq = np.asarray(B[tr].sum(0)).ravel()
    order = np.argsort(-freq, kind="stable")
    keep = np.sort(order[:min(int(n_peaks), int((freq > 0).sum()))])
    Bk = sp.csr_matrix(B[:, keep])
    # Signac TF-IDF (method 1): log1p(TF * IDF * 1e4); IDF from training cells
    rs = np.asarray(Bk.sum(1)).ravel()
    rs[rs == 0] = 1
    idf = len(tr) / np.maximum(np.asarray(Bk[tr].sum(0)).ravel(), 1)
    Y = sp.csr_matrix(sp.diags((1 / rs).astype(np.float32)) @ Bk @ sp.diags((idf * 1e4).astype(np.float32)))
    Y.data = np.log1p(Y.data)
    nc = int(min(n_comps, len(keep) - 1, len(tr) - 1))
    svd = TruncatedSVD(n_components=nc, algorithm="randomized", n_iter=4, random_state=ctx.seed).fit(Y[tr])
    Z = svd.transform(Y)
    if scale_components:   # Signac RunSVD scales each component (train mean/sd)
        mu, sd = Z[tr].mean(0), Z[tr].std(0)
        sd[sd == 0] = 1
        Z = (Z - mu) / sd
    r = [float(np.corrcoef(Z[:, j], depth)[0, 1]) for j in range(min(3, nc))]
    df = str(drop_first).lower()
    drop = abs(r[0]) > drop_depth_r if df == "auto" else df in ("true", "1", "yes")
    notes = [f"LSI component 1 vs log depth r = {r[0]:.2f}; " +
             ("dropped (sequencing-depth axis)" if drop else "kept")]
    if drop:
        Z = Z[:, 1:]
    metrics = {f"depth_r_comp{j + 1}": _r4(v) for j, v in enumerate(r)}
    metrics.update({"dropped_comp1": int(drop), "n_comps": int(Z.shape[1]), "n_peaks_used": int(len(keep))})
    meta = {"modality": a.meta.get("modality"), "method": "tfidf_lsi", "dropped_comp1": bool(drop)}
    return ToolResult(outputs={"embedding": Artifact("embedding", Z.astype(np.float32), meta)},
                      metrics=metrics, notes=notes)


# ================================================================ integration

@tool("concat_fusion")
def concat_fusion(ctx: ToolContext, inputs: dict, n_comps: int = 50, **_) -> ToolResult:
    from sklearn.decomposition import PCA

    tr = ctx.train_idx
    blocks, mods = [], []
    for s in ("a", "b", "c"):
        if s not in inputs:
            continue
        E = np.asarray(inputs[s].data, np.float64)
        mu, sd = E[tr].mean(0), E[tr].std(0)
        sd[sd == 0] = 1
        # standardize columns, then give the block unit total variance so no modality dominates
        blocks.append((E - mu) / sd / np.sqrt(E.shape[1]))
        mods.append(inputs[s].meta.get("modality", s))
    D = np.hstack(blocks)
    nc = int(min(n_comps, D.shape[1], len(tr) - 1))
    m = PCA(n_components=nc, random_state=ctx.seed).fit(D[tr])
    Z = m.transform(D).astype(np.float32)
    return ToolResult(outputs={"embedding": Artifact("embedding", Z, {"modalities": mods, "method": "concat_pca"})},
                      metrics={"n_blocks": len(blocks), "n_comps": nc,
                               "explained_variance_ratio_sum": _r4(m.explained_variance_ratio_.sum())})


@tool("wnn")
def wnn(ctx: ToolContext, inputs: dict, k: int = 20, n_multineighbors: int = 200, l2norm: bool = True,
        **_) -> ToolResult:
    import anndata as ad
    import mudata as md
    import muon as mu
    import scanpy as sc

    mods, ads = [], {}
    for s in ("a", "b"):
        E = np.asarray(inputs[s].data, np.float32)
        if l2norm:  # muon / Seurat: unit-norm rows before per-modality kNN
            E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        x = ad.AnnData(np.zeros((E.shape[0], 1), np.float32), obs=pd.DataFrame(index=ctx.ds.obs.index.astype(str)),
                       var=pd.DataFrame(index=[f"{s}_dummy"]))
        x.obsm["X_rep"] = E
        sc.pp.neighbors(x, use_rep="X_rep", n_neighbors=k, random_state=ctx.seed)
        # muon indexes rows as 2-D (spmatrix semantics); scanpy may store sparse arrays
        for key in list(x.obsp.keys()):
            x.obsp[key] = sp.csr_matrix(x.obsp[key])
        ads[s] = x
        mods.append(inputs[s].meta.get("modality", s))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mdata = md.MuData(ads)
        mu.pp.neighbors(mdata, n_neighbors=k, n_multineighbors=min(n_multineighbors, ctx.ds.n - 1),
                        key_added="wnn", random_state=ctx.seed)
    G = sp.csr_matrix(mdata.obsp["wnn_connectivities"])
    wa = mdata.obs["a:mod_weight"].to_numpy(np.float64)
    wb = mdata.obs["b:mod_weight"].to_numpy(np.float64)
    tab = pd.DataFrame({f"weight_{mods[0]}": wa, f"weight_{mods[1]}": wb}, index=ctx.ds.obs.index)
    return ToolResult(
        outputs={"graph": Artifact("graph", G, {"k": k, "method": "wnn", "modalities": mods}),
                 "table": Artifact("table", tab, {"description": "per-cell WNN modality weights"})},
        metrics={"mean_weight_a": _r4(wa.mean()), "frac_weight_a_gt_half": _r4((wa > 0.5).mean()),
                 "mean_degree": _r4((G > 0).sum(1).mean())},
        notes=[f"modality a = {mods[0]}, b = {mods[1]}"])


# ================================================================ markers / annotation

def _norm_for_test(X: sp.csr_matrix, kind: str) -> sp.csr_matrix:
    """Log-normalized data for marker tests: RNA log1p(CP10k); ATAC binarized then log1p(CP10k)."""
    if kind == "atac_counts":
        X = (X > 0).astype(np.float32)
    return _lognorm(X)


@tool("markers")
def markers(ctx: ToolContext, inputs: dict, n_top: int = 25, min_pct: float = 0.01, max_features: int = 30000,
            **_) -> ToolResult:
    import anndata as ad
    import scanpy as sc

    a = inputs["counts"]
    lab = np.asarray(inputs["labels"].data).astype(str)
    kind = _kind(a)
    X = _csr(a)
    fn = _feature_names(a)
    vals, cnt = np.unique(lab[lab != ""], return_counts=True)
    groups = vals[cnt >= 3]
    if len(groups) < 2:
        raise ToolError("markers needs at least two groups with >= 3 cells each")
    cells = np.where(np.isin(lab, groups))[0]
    Xn = _norm_for_test(X[cells], kind)
    pct = np.asarray((Xn > 0).mean(0)).ravel()
    feat = np.where(pct >= min_pct)[0]
    if max_features and len(feat) > max_features:   # keep the most frequently detected features
        feat = np.sort(feat[np.argsort(-pct[feat], kind="stable")[:max_features]])
    names = pd.Index(fn[feat].astype(str))
    ad_ = ad.AnnData(Xn[:, feat], obs=pd.DataFrame({"g": pd.Categorical(lab[cells])}),
                     var=pd.DataFrame(index=names))
    ad_.var_names_make_unique()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.tl.rank_genes_groups(ad_, "g", method="wilcoxon", use_raw=False, pts=True, n_genes=ad_.n_vars)
        full = sc.get.rank_genes_groups_df(ad_, group=None)
    full = full.rename(columns={"names": "feature", "logfoldchanges": "logFC", "pvals_adj": "pval_adj",
                                "pct_nz_group": "pct_in", "pct_nz_reference": "pct_out", "scores": "score"})
    sig = full[(full["pval_adj"] < 0.05) & (full["logFC"] > 0.25)]
    n_sig = sig.groupby("group", observed=True).size().reindex(groups, fill_value=0)
    top = (full[full["logFC"] > 0].sort_values(["group", "score"], ascending=[True, False])
           .groupby("group", observed=True).head(n_top).reset_index(drop=True))
    top = top[["group", "feature", "logFC", "pval_adj", "pct_in", "pct_out", "score"]]
    notes = []
    if _single_sample(ctx):
        notes.append("single sample: cells are not independent replicates; p-values are descriptive")
    if kind == "atac_counts":
        notes.append("differential accessibility on binarized peaks (Wilcoxon, one-vs-rest)")

    # dotplot of the top 3 features per group: colour = scaled mean, size = fraction detected
    plt = _plt()
    sel = list(dict.fromkeys(top.groupby("group", observed=True).head(3)["feature"]))
    figs = []
    if sel:
        sub = ad_[:, sel]
        M = np.vstack([np.asarray(sub.X[(sub.obs["g"] == g).to_numpy()].mean(0)).ravel() for g in groups])
        P = np.vstack([np.asarray((sub.X[(sub.obs["g"] == g).to_numpy()] > 0).mean(0)).ravel() for g in groups])
        rng_ = M.max(0) - M.min(0)
        Ms = (M - M.min(0)) / np.where(rng_ > 0, rng_, 1)
        fig, ax = plt.subplots(figsize=(max(6, 0.32 * len(sel) + 2), max(3, 0.3 * len(groups) + 1.5)))
        yy, xx = np.meshgrid(np.arange(len(groups)), np.arange(len(sel)), indexing="ij")
        scat = ax.scatter(xx.ravel(), yy.ravel(), s=P.ravel() * 120, c=Ms.ravel(), cmap="Reds",
                          edgecolors="grey", linewidths=0.3)
        ax.set_xticks(range(len(sel)), sel, rotation=90, fontsize=7)
        ax.set_yticks(range(len(groups)), groups, fontsize=8)
        ax.set_xlim(-0.7, len(sel) - 0.3)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        fig.colorbar(scat, ax=ax, label="scaled mean", shrink=0.6)
        ax.set_title("top 3 markers per group (dot size = fraction detected)")
        figs.append(_savefig(ctx, fig, "dotplot"))
    return ToolResult(
        outputs={"table": Artifact("table", top, {"description": f"top {n_top} markers per group (Wilcoxon one-vs-rest)",
                                                  "modality": a.meta.get("modality")})},
        metrics={"n_groups": int(len(groups)), "median_n_sig_markers": _r4(np.median(n_sig.to_numpy())),
                 "n_features_tested": int(len(feat))},
        figures=figs, notes=notes,
        tables={"top5": top.groupby("group", observed=True).head(5)[["group", "feature", "logFC", "pval_adj"]]
                .round(4).to_dict(orient="records")})


@tool("marker_annotation")
def marker_annotation(ctx: ToolContext, inputs: dict, panel: str = "pbmc", min_margin: float = 0.1,
                      min_score: float = 0.0, **_) -> ToolResult:
    a = inputs["counts"]
    if _kind(a) == "atac_counts":
        raise ToolError("marker_annotation scores gene panels; give it RNA counts")
    types = load_panel(panel)
    Xl = _lognorm(_csr(a))
    S, used = panel_scores(Xl, _feature_names(a), types, ctx.seed)
    if S.shape[1] < 2:
        raise ToolError(f"fewer than two panel types have >= 2 marker genes in this data; check gene "
                        f"symbols / species for panel {panel!r}")
    rows = []
    if "labels" in inputs:
        cl = np.asarray(inputs["labels"].data).astype(str)
        out = np.full(len(cl), "", dtype=object)
        for c in np.unique(cl[cl != ""]):
            idx = cl == c
            lab_, path, b, m, run = assign_tree(S[idx].mean(0), types, min_margin, min_score)
            out[idx] = lab_
            rows.append({"cluster": c, "n_cells": int(idx.sum()), "cell_type": lab_, "path": path,
                         "score": round(b, 4), "margin": round(m, 4) if np.isfinite(m) else None,
                         "runner_up": run})
        tab = pd.DataFrame(rows)
        mode = "cluster"
    else:   # per-cell assignment
        res = [assign_tree(S.iloc[i], types, min_margin, min_score) for i in range(len(S))]
        out = np.array([r[0] for r in res], dtype=object)
        tab = pd.DataFrame({"cell": ctx.ds.obs.index, "cell_type": out, "path": [r[1] for r in res],
                            "score": [r[2] for r in res], "margin": [r[3] for r in res]})
        mode = "cell"
    out = out.astype(str)
    abst = float(np.mean(out == UNASSIGNED))
    assigned = out[(out != UNASSIGNED) & (out != "")]
    parents = {t["parent"] for t in types}
    n_leaf = int(sum(x not in parents for x in assigned))   # cells labelled at the finest panel level
    notes = [f"label-free annotation from the '{panel}' marker panel ({mode}-level mean scanpy score_genes; "
             f"tree descent stops at the coarser type when the sibling margin < {min_margin})"]
    if panel == "pbmc":
        notes.append("panel provenance: the bundled PBMC panel's NK markers were revised once during tool "
                     "development after inspecting agreement with the GLUE reference labels of this 10x PBMC dataset "
                     "(cytotoxic T/MAIT cells were being called NK); agreement of this annotation with those labels is "
                     "therefore not a fully independent estimate")
    missing = [t["name"] for t in types if t["name"] not in used]
    if missing:
        notes.append(f"panel types skipped (< 2 marker genes present): {missing}")
    return ToolResult(
        outputs={"labels": Artifact("labels", out, {"kind": "annotation", "method": "marker_panel", "panel": panel}),
                 "table": Artifact("table", tab, {"description": f"{mode} -> cell type, score, margin"})},
        metrics={"n_types_assigned": int(len(np.unique(assigned))), "abstention_rate": _r4(abst),
                 "frac_cells_finest_level": _r4(n_leaf / max(len(out), 1))},
        notes=notes,
        tables={"assignment": tab.round(4).to_dict(orient="records")} if mode == "cluster" else {})


# ================================================================ peak-gene links

def _select_genes(ctx, Xr: sp.csr_matrix, gnames: np.ndarray, genes, labels, n_genes: int) -> tuple[np.ndarray, str]:
    """Gene indices to link: explicit list > top markers of the given groups > top HVGs."""
    import anndata as ad
    import scanpy as sc

    if genes:
        want = [g.strip() for g in (genes.split(",") if isinstance(genes, str) else genes)]
        pos = {g: i for i, g in enumerate(gnames)}
        idx = np.array([pos[g] for g in want if g in pos], dtype=int)
        return idx, "given list"
    if labels is not None:
        lab = np.asarray(labels).astype(str)
        vals, cnt = np.unique(lab[lab != ""], return_counts=True)
        groups = vals[cnt >= 5]
        if len(groups) >= 2:
            cells = np.isin(lab, groups)
            Xn = _lognorm(Xr[cells])
            det = np.where(np.asarray((Xn > 0).mean(0)).ravel() >= 0.05)[0]
            a = ad.AnnData(Xn[:, det], obs=pd.DataFrame({"g": pd.Categorical(lab[cells])}))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sc.tl.rank_genes_groups(a, "g", method="t-test", use_raw=False)
                df = sc.get.rank_genes_groups_df(a, group=None)
            df = df[df["logfoldchanges"] > 0.5].sort_values("scores", ascending=False)
            per = max(1, int(np.ceil(n_genes / len(groups))))
            pick = df.groupby("group", observed=True).head(per)["names"].astype(int)
            idx = det[np.array(list(dict.fromkeys(pick)), dtype=int)][:n_genes]
            return idx, f"top markers of {len(groups)} groups"
    ng = int(min(n_genes, Xr.shape[1]))
    try:
        a = ad.AnnData(Xr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=ng)
        return np.where(a.var["highly_variable"].to_numpy())[0], "top seurat_v3 HVGs"
    except Exception:  # loess can fail on small samples; binned-trend variant instead
        from ..features import select_hvg

        return select_hvg(Xr, ng, np.arange(Xr.shape[0])), "top HVGs (binned variance trend)"


def _metacells(ctx, Z: np.ndarray, size: int) -> np.ndarray:
    """Non-overlapping metacells: k-means on the embedding with ~`size` cells per group."""
    from sklearn.cluster import KMeans

    m = max(10, Z.shape[0] // size)
    return KMeans(n_clusters=m, n_init=1, random_state=ctx.seed).fit_predict(Z)


@tool("peak_gene_links")
def peak_gene_links(ctx: ToolContext, inputs: dict, genes: list | str | None = None, n_genes: int = 200,
                    window: int = 100000, metacell_size: int = 50, n_null: int = 1000, fdr: float = 0.05,
                    **_) -> ToolResult:
    from statsmodels.stats.multitest import multipletests

    ra, aa = inputs["rna"], inputs["atac"]
    if _kind(ra) == "atac_counts" or _kind(aa) == "rna_counts":
        raise ToolError("peak_gene_links: wire RNA counts to 'rna' and ATAC counts to 'atac'")
    Xr, Xa = _csr(ra), _csr(aa)
    gnames = _feature_names(ra)
    giv, piv = _intervals(ra), _intervals(aa)
    rng = np.random.default_rng(ctx.seed)
    labels = inputs["labels"].data if "labels" in inputs else None
    gidx, gsrc = _select_genes(ctx, Xr, gnames, genes, labels, n_genes)
    gidx = np.array([g for g in gidx if giv.at[g, "chrom"] != ""], dtype=int)
    if len(gidx) == 0:
        raise ToolError("no selected gene has a genomic interval")

    # metacells on the given embedding, else on a quick RNA PCA
    if "embedding" in inputs:
        Z, zsrc = np.asarray(inputs["embedding"].data, np.float32), "given embedding"
    else:
        from sklearn.decomposition import PCA

        Xl = _lognorm(Xr)
        v = np.asarray(Xl.power(2).mean(0)).ravel() - np.asarray(Xl.mean(0)).ravel() ** 2
        hv = np.argsort(-v)[:2000]
        D = Xl[:, hv].toarray()
        D = (D - D.mean(0)) / np.maximum(D.std(0), 1e-6)
        Z = PCA(n_components=min(30, D.shape[1] - 1), random_state=ctx.seed).fit_transform(D)
        zsrc = "RNA PCA (top-variance genes)"
    mc = _metacells(ctx, Z, metacell_size)
    sizes = np.bincount(mc)
    good = np.where(sizes >= max(3, int(0.2 * metacell_size)))[0]
    M = sp.csr_matrix((np.ones(len(mc), np.float32), (mc, np.arange(len(mc)))), shape=(mc.max() + 1, len(mc)))[good]
    m = M.shape[0]
    if m < 8:
        raise ToolError(f"only {m} metacells; lower metacell_size (now {metacell_size})")
    # pseudobulk: log1p(CP10k) for genes, log1p(CPM) for peaks
    lib_r = np.asarray(M @ np.asarray(Xr.sum(1)).ravel()).ravel()
    G = np.log1p(np.asarray((M @ Xr[:, gidx]).todense()) / lib_r[:, None] * 1e4)
    A = M @ Xa
    lib_a = np.asarray(A.sum(1)).ravel()
    A = np.log1p(np.asarray(A.todense(), dtype=np.float32) / lib_a[:, None].astype(np.float32) * 1e6)
    Gz, Az = _zcols(G), _zcols(A).astype(np.float32)
    pvar = A.std(0) > 0
    # accessibility bins (deciles of mean pseudobulk accessibility) for null matching
    pm = A.mean(0)
    edges = np.quantile(pm[pvar], np.linspace(0, 1, 11)[1:-1])
    pbin = np.searchsorted(edges, pm)
    pchrom = piv["chrom"].to_numpy()
    pc = ((piv["start"] + piv["end"]) // 2).to_numpy()
    ok_peak = pvar & (pchrom != "")
    by_chrom = {c: np.where(ok_peak & (pchrom == c))[0] for c in np.unique(pchrom[ok_peak])}
    by_chrom = {c: ix[np.argsort(pc[ix])] for c, ix in by_chrom.items()}

    rows, null_all = [], []
    for j, g in enumerate(gidx):
        c, gs, ge = giv.at[g, "chrom"], giv.at[g, "start"], giv.at[g, "end"]
        if c not in by_chrom or Gz[:, j].std() == 0:
            continue
        ix = by_chrom[c]
        lo, hi = np.searchsorted(pc[ix], gs - window), np.searchsorted(pc[ix], ge + window, side="right")
        cand = ix[lo:hi]
        dist = np.minimum(np.abs(pc[cand] - gs), np.abs(pc[cand] - ge))
        cand, dist = cand[dist <= window], dist[dist <= window]
        if len(cand) == 0:
            continue
        r = Gz[:, j] @ Az[:, cand] / m
        # null: peaks on other chromosomes, sampled with the cis peaks' accessibility-bin mix
        other = np.where(ok_peak & (pchrom != c))[0]
        bins_c = np.bincount(pbin[cand], minlength=10)
        alloc = np.floor(n_null * bins_c / bins_c.sum()).astype(int)
        alloc[np.argmax(bins_c)] += n_null - alloc.sum()
        if len(other) == 0:
            raise ToolError("peak_gene_links needs peaks on more than one chromosome for its null")
        nul = []
        for b in np.where(alloc > 0)[0]:
            pool = other[pbin[other] == b]
            if len(pool) == 0:   # no matched peak in this bin elsewhere: nearest non-empty bin
                d = np.abs(pbin[other] - b)
                pool = other[d == d.min()]
            nul.append(rng.choice(pool, size=alloc[b], replace=len(pool) < alloc[b]))
        nul = np.concatenate(nul)
        rn = Gz[:, j] @ Az[:, nul] / m
        null_all.append(rn)
        arn = np.sort(np.abs(rn))
        # two-sided empirical p against this gene's matched trans null
        p = (1 + len(arn) - np.searchsorted(arn, np.abs(r), side="left")) / (1 + len(arn))
        for pk, d, rv, pv in zip(cand, dist, r, p):
            rows.append((gnames[g], pk, c, int(d), float(rv), float(pv)))
    if not rows:
        raise ToolError("no gene has peaks within the window; check intervals / window")
    pnames = _feature_names(aa)
    tab = pd.DataFrame(rows, columns=["gene", "peak", "chrom", "distance", "r", "p"])
    tab["peak"] = pnames[tab["peak"].to_numpy(int)]
    tab["fdr"] = multipletests(tab["p"].to_numpy(), method="fdr_bh")[1]
    tab = tab.sort_values(["fdr", "r"], ascending=[True, False]).reset_index(drop=True)
    nulls = np.concatenate(null_all)
    sig = tab[tab["fdr"] < fdr]
    metrics = {"n_genes_tested": int(tab["gene"].nunique()), "n_pairs_tested": int(len(tab)),
               "n_significant": int(len(sig)),
               "frac_positive_among_sig": _r4((sig["r"] > 0).mean()) if len(sig) else 0.0,
               "median_r_sig": _r4(sig["r"].median()) if len(sig) else 0.0,
               "median_r_tested": _r4(tab["r"].median()), "null_median_r": _r4(np.median(nulls)),
               "n_metacells": int(m)}
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    bins = np.linspace(-1, 1, 61)
    ax.hist(nulls, bins=bins, density=True, alpha=0.5, color="grey", label="null (other chromosomes)")
    ax.hist(tab["r"], bins=bins, density=True, alpha=0.6, color="#C44E52", label=f"cis (<= {window // 1000} kb)")
    ax.set_xlabel("Pearson r across metacells (expression vs accessibility)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    ax.set_title(f"{metrics['n_significant']} / {metrics['n_pairs_tested']} links at FDR < {fdr}")
    figs = [_savefig(ctx, fig, "r_distribution")]
    notes = [f"genes: {gsrc}; metacells: {m} k-means groups (~{metacell_size} cells) on {zsrc}",
             "gene strand unknown: 10x gene intervals used as the locus and the TSS assumed at either end; "
             f"peaks within {window // 1000} kb of either end are tested (distance = to the nearer end)",
             "p-values are empirical against the same gene's correlation with accessibility-matched peaks "
             "on other chromosomes, which absorbs cell-type covariation; links are correlational"]
    if _single_sample(ctx):
        notes.append("single sample: metacells are not independent replicates")
    return ToolResult(outputs={"table": Artifact("table", tab, {"description": "cis peak-gene correlations"})},
                      metrics=metrics, figures=figs, notes=notes,
                      tables={"top_links": tab.head(20).round(4).to_dict(orient="records")})


# ================================================================ graph comparison

def _topk_sets(G: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Binary n x n matrix with each row's k largest off-diagonal weights."""
    G = sp.csr_matrix(G, dtype=np.float32, copy=True)
    G.setdiag(0)
    G.eliminate_zeros()
    rows, cols = [], []
    for i in range(G.shape[0]):
        s, e = G.indptr[i], G.indptr[i + 1]
        c, w = G.indices[s:e], G.data[s:e]
        if len(c) > k:
            c = c[np.argpartition(-w, k - 1)[:k]]
        rows.append(np.full(len(c), i))
        cols.append(c)
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=G.shape)


def _knn_sets(Z: np.ndarray, k: int) -> sp.csr_matrix:
    from sklearn.neighbors import NearestNeighbors

    n = Z.shape[0]
    ind = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(Z).kneighbors(Z, return_distance=False)
    ind = ind[:, 1:]
    return sp.csr_matrix((np.ones(ind.size, np.float32), (np.repeat(np.arange(n), ind.shape[1]), ind.ravel())),
                         shape=(n, n))


def _jaccard(A: sp.csr_matrix, B: sp.csr_matrix) -> float:
    inter = np.asarray(A.multiply(B).sum(1)).ravel()
    union = np.asarray(A.sum(1)).ravel() + np.asarray(B.sum(1)).ravel() - inter
    return float(np.mean(inter / np.maximum(union, 1)))


def _heldout_r2(G: sp.csr_matrix, R: np.ndarray) -> float:
    """R^2 of predicting a reference embedding from graph-weighted neighbour averages (self excluded)."""
    W = sp.csr_matrix(G, dtype=np.float64, copy=True)
    W.setdiag(0)
    W.eliminate_zeros()
    d = np.asarray(W.sum(1)).ravel()
    d[d == 0] = 1
    Rc = R - R.mean(0)
    Rs = Rc / np.maximum(Rc.std(0), 1e-12)
    P = sp.diags(1 / d) @ W @ Rs
    return float(1 - np.sum((Rs - P) ** 2) / np.sum(Rs ** 2))


@tool("graph_compare")
def graph_compare(ctx: ToolContext, inputs: dict, k: int = 15, resolution: float = 1.0, n_subsamples: int = 3,
                  subsample_frac: float = 0.8, panel: str = "pbmc", **_) -> ToolResult:
    from sklearn.metrics import adjusted_rand_score

    cands = inputs["candidates"]
    n = ctx.ds.n
    refs = {s: np.asarray(inputs[s].data, np.float64) for s in ("rna", "atac") if s in inputs}
    ref_sets = {s: _knn_sets(R, k) for s, R in refs.items()}
    notes, root_best = [], None
    if "counts" in inputs:
        types = load_panel(panel)
        roots = [t for t in types if t["parent"] is None]
        S, _u = panel_scores(_lognorm(_csr(inputs["counts"])), _feature_names(inputs["counts"]), roots, ctx.seed)
        if S.shape[1] >= 2:
            root_best = S.to_numpy().argmax(1)
            Sv = S.to_numpy()
        else:
            notes.append("marker_coherence skipped: fewer than two lineage panels have genes in this data")
    per, ncl = {}, {}
    for name, a in cands.items():
        G = sp.csr_matrix(a.data) if a.type == "graph" else knn_connectivities(np.asarray(a.data), k, ctx.seed)
        met = {}
        # (a) stability of Leiden under 80% subsampling
        full = leiden_labels(G, resolution, ctx.seed)
        ncl[name] = int(len(np.unique(full)))
        rng = np.random.default_rng(ctx.seed)
        aris = []
        for i in range(n_subsamples):
            idx = np.sort(rng.choice(n, int(subsample_frac * n), replace=False))
            sub = leiden_labels(G[idx][:, idx], resolution, ctx.seed + i + 1)
            aris.append(adjusted_rand_score(full[idx], sub))
        met["stability_ari"] = _r4(np.mean(aris))
        # (b) neighbour agreement with each modality's own kNN graph; (d) held-out modality prediction
        if ref_sets:
            C = _topk_sets(G, k)
            ag, r2 = {}, {}
            for s in ref_sets:
                ag[s] = _jaccard(C, ref_sets[s])
                r2[s] = _heldout_r2(G, refs[s])
                met[f"modality_agreement_{s}"] = _r4(ag[s])
                met[f"heldout_r2_{s}"] = _r4(r2[s])
            met["balanced_agreement"] = _r4(min(ag.values()))
            met["heldout_modality_r2"] = _r4(np.mean(list(r2.values())))
        # (c) marker coherence: cells whose own best lineage panel equals their cluster's best panel
        if root_best is not None:
            cl_best = {c: Sv[full == c].mean(0).argmax() for c in np.unique(full)}
            met["marker_coherence"] = _r4(np.mean(root_best == np.array([cl_best[c] for c in full])))
        per[name] = met
    hib = {m: True for met in per.values() for m in met}
    # figure: one bar panel per metric
    plt = _plt()
    mets = list(hib)
    fig, axes = plt.subplots(1, len(mets), figsize=(2.6 * len(mets), 3.2), squeeze=False)
    names = list(per)
    for ax, mname in zip(axes[0], mets):
        v = [per[c].get(mname, np.nan) for c in names]
        ax.bar(range(len(names)), v, color=plt.cm.tab10(np.arange(len(names)) % 10))
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax.set_title(mname, fontsize=9)
    fig.tight_layout()
    figs = [_savefig(ctx, fig, "graph_compare")]
    notes.append("label-free metrics: stability = mean ARI of Leiden on subsamples vs the full graph; "
                 "modality agreement = Jaccard of top-k neighbours vs each modality's own kNN; heldout R^2 = "
                 "predicting each modality's embedding from graph-neighbour averages; marker coherence = "
                 "fraction of cells whose best lineage panel matches their Leiden cluster's best panel")
    if refs:
        notes.append("a candidate built from one modality trivially agrees with it; compare the balanced/mean metrics")
    return ToolResult(metrics={"per_candidate": per, "higher_is_better": hib}, figures=figs, notes=notes,
                      tables={"n_clusters_leiden": ncl})


# ================================================================ label audit

@tool("label_audit")
def label_audit(ctx: ToolContext, inputs: dict, panel: str = "pbmc", **_) -> ToolResult:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    L = inputs["labels"]
    pred = np.asarray(L.data).astype(str)
    ref = ctx.labels()
    if ref is None:
        raise ToolError("label_audit needs reference labels in the dataset")
    ref = np.asarray(ref).astype(str)
    has_ref = (ref != "") & (ref != "nan")
    abst = (pred == "") | (pred == UNASSIGNED)
    both = has_ref & ~abst
    metrics = {"n_matched": int(both.sum()), "n_unmatched": int((~has_ref).sum()),
               "abstention_rate": _r4(abst[has_ref].mean()) if has_ref.any() else 0.0,
               "ari": _r4(adjusted_rand_score(ref[both], pred[both])),
               "nmi": _r4(normalized_mutual_info_score(ref[both], pred[both]))}
    notes = ["audit against reference labels (reporting only, not used for selection)"]
    if L.meta.get("kind") == "annotation":
        types = load_panel(panel)
        cache: dict = {}

        def h(x):
            if x not in cache:
                cache[x] = harmonize_name(x, types)
            return cache[x]
        rp = np.array([h(x) for x in ref], dtype=object)
        pp = np.array([h(x) for x in pred], dtype=object)
        ok = both & (rp != None) & (pp != None)  # noqa: E711
        exact = np.array([rp[i] == pp[i] for i in np.where(ok)[0]])
        consistent = np.array([pp[i] == rp[i] or pp[i] in _ancestors(rp[i], types) for i in np.where(ok)[0]])
        lineage = np.array([_root(pp[i], types) == _root(rp[i], types) for i in np.where(ok)[0]])
        metrics.update({"accuracy": _r4(consistent.mean()) if ok.any() else 0.0,
                        "accuracy_exact": _r4(exact.mean()) if ok.any() else 0.0,
                        "accuracy_lineage": _r4(lineage.mean()) if ok.any() else 0.0,
                        "n_reference_unmapped": int((has_ref & (rp == None)).sum())})  # noqa: E711
        notes.append("annotation names harmonized onto the panel tree by token-subset alias matching; "
                     "accuracy counts a prediction correct when it equals the reference type or one of its "
                     "ancestors (coarser but consistent); accuracy_exact requires the same type; "
                     "accuracy_lineage compares root lineages; computed on assigned cells only")
        unm = sorted({x for x in ref[has_ref] if h(x) is None})
        if unm:
            notes.append(f"reference names without a panel match (excluded from accuracy): {unm}")
    # contingency heatmap, rows normalized (prediction -> reference composition)
    import seaborn as sns

    plt = _plt()
    ct = pd.crosstab(pd.Series(pred[has_ref], name="labels"), pd.Series(ref[has_ref], name="reference"))
    frac = ct.div(ct.sum(1), axis=0)
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * ct.shape[1] + 2), max(4, 0.35 * ct.shape[0] + 1.5)))
    sns.heatmap(frac, cmap="Blues", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "fraction of row"},
                annot=ct.shape[0] * ct.shape[1] <= 400, fmt=".2f", annot_kws={"fontsize": 6})
    ax.set_title(f"labels vs reference (ARI {metrics['ari']:.2f}, NMI {metrics['nmi']:.2f})")
    figs = [_savefig(ctx, fig, "contingency")]
    return ToolResult(metrics=metrics, figures=figs, notes=notes,
                      tables={"contingency": ct.to_dict()})


# ================================================================ smoke cases

def _smoke_rna_matrix(ds, ctx):
    from ..invoke import data_artifact, invoke

    return invoke("normalize_hvg", ctx, {"counts": data_artifact(ds, "rna")}, {"n_hvg": 1000}).outputs["matrix"]


def _smoke_rna_pca(ds, ctx):
    from ..invoke import invoke

    return invoke("pca", ctx, {"matrix": _smoke_rna_matrix(ds, ctx)}, {"n_comps": 20}).outputs["embedding"]


def _smoke_graph_compare(ds, ctx):
    r, a = _smoke_rna_pca(ds, ctx), _smoke_atac_lsi(ds, ctx)
    return ({"candidates": {"rna_pca": r, "atac_lsi": a}, "rna": r, "atac": a, "counts": _da(ds, "rna")},
            {"n_subsamples": 2})


def _smoke_atac_lsi(ds, ctx):
    from ..invoke import data_artifact, invoke

    return invoke("tfidf_lsi", ctx, {"counts": data_artifact(ds, "atac")}, {"n_comps": 20}).outputs["embedding"]


def _smoke_clusters(ds, ctx):
    from ..invoke import invoke

    G = knn_connectivities(_smoke_rna_pca(ds, ctx).data, 15, ctx.seed)
    return invoke("leiden", ctx, {"graph": Artifact("graph", G, {"k": 15})}).outputs["labels"]


def _da(ds, mod):
    from ..invoke import data_artifact

    return data_artifact(ds, mod)


SMOKE = {
    "qc_metrics": {"data": "pbmc", "build": lambda ds, ctx: ({"counts": _da(ds, "rna")}, {})},
    "normalize_hvg": {"data": "pbmc", "build": lambda ds, ctx: ({"counts": _da(ds, "rna")}, {"n_hvg": 1000})},
    "pca": {"data": "pbmc", "build": lambda ds, ctx: ({"matrix": _smoke_rna_matrix(ds, ctx)}, {"n_comps": 20})},
    "tfidf_lsi": {"data": "pbmc", "build": lambda ds, ctx: ({"counts": _da(ds, "atac")}, {"n_comps": 20})},
    "concat_fusion": {"data": "pbmc", "build": lambda ds, ctx: (
        {"a": _smoke_rna_pca(ds, ctx), "b": _smoke_atac_lsi(ds, ctx)}, {"n_comps": 20})},
    "wnn": {"data": "pbmc", "build": lambda ds, ctx: (
        {"a": _smoke_rna_pca(ds, ctx), "b": _smoke_atac_lsi(ds, ctx)}, {"k": 15, "n_multineighbors": 100})},
    "markers": {"data": "pbmc", "build": lambda ds, ctx: (
        {"counts": _da(ds, "rna"), "labels": _smoke_clusters(ds, ctx)}, {"n_top": 10})},
    "marker_annotation": {"data": "pbmc", "build": lambda ds, ctx: (
        {"counts": _da(ds, "rna"), "labels": _smoke_clusters(ds, ctx)}, {})},
    "peak_gene_links": {"data": "pbmc", "build": lambda ds, ctx: (
        {"rna": _da(ds, "rna"), "atac": _da(ds, "atac")}, {"n_genes": 50, "metacell_size": 20, "n_null": 300})},
    "graph_compare": {"data": "pbmc", "build": _smoke_graph_compare},
    "label_audit": {"data": "pbmc", "build": lambda ds, ctx: ({"labels": _smoke_clusters(ds, ctx)}, {})},
}
