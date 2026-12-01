"""Single-cell family on a tiny simulated RNA + ATAC dataset (fast, CPU)."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bioagent.core import Artifact
from bioagent.data import Dataset, Modality, stratified_split
from bioagent.invoke import data_artifact, invoke, quick_context
from bioagent.registry import load_records, schema_problems
from bioagent.tools.singlecell import harmonize_name, load_panel

TYPES = {"CD14 Mono": ["CD14", "LYZ", "FCN1", "S100A8", "S100A9", "CTSS", "MNDA", "VCAN", "S100A12", "CSF3R"],
         "B naive": ["MS4A1", "CD79A", "CD79B", "BANK1", "CD19", "PAX5", "TCL1A", "IGHD", "FCER2", "IL4R"],
         "NK": ["GNLY", "NKG7", "KLRF1", "NCR1", "TYROBP", "NCAM1", "SH2D1B"]}


def make_multiome(seed=0, n=360, n_bg=300, n_peaks=400):
    """Three cell types with type-specific marker genes (real PBMC symbols), MT- genes, and ATAC peaks
    near each gene (half of them co-accessible with the gene's expression)."""
    rng = np.random.default_rng(seed)
    y = np.repeat(list(TYPES), n // 3)
    genes = sorted({g for v in TYPES.values() for g in v}) + [f"BG{i}" for i in range(n_bg)] + ["MT-CO1", "MT-ND1"]
    p = len(genes)
    base = rng.gamma(1.0, 0.5, p)
    mu = np.tile(base, (n, 1))
    for t, gs in TYPES.items():
        for g in gs:
            mu[y == t, genes.index(g)] += 6.0
    lib = rng.lognormal(0, 0.3, n)[:, None]
    rna = rng.poisson(mu * lib).astype(np.float32)
    # gene i on chr1 at 1 Mb spacing; each gene gets one nearby peak; extra random peaks elsewhere
    gint = [f"chr1:{1_000_000 * (i + 1)}-{1_000_000 * (i + 1) + 20_000}" for i in range(p)]
    pint, cols = [], []
    for i in range(p):
        s = 1_000_000 * (i + 1) - 5_000
        pint.append(f"chr1:{s}-{s + 500}")
        coupled = i % 2 == 0
        lam = 0.2 + (0.8 * rna[:, i] / (rna[:, i].mean() + 1e-6) if coupled else 0.5)
        cols.append(rng.poisson(np.broadcast_to(lam * 0.3, (n,))))
    for j in range(n_peaks - p):
        s = rng.integers(1e6, 1e8)
        pint.append(f"chr2:{s}-{s + 500}")
        cols.append(rng.poisson(0.3 + 0.3 * (y == list(TYPES)[j % 3]), n))
    atac = np.column_stack(cols).astype(np.float32)
    obs = pd.DataFrame({"cell_type": y}, index=[f"c{i}" for i in range(n)])
    gm = pd.DataFrame({"interval": gint}, index=genes)
    pm = pd.DataFrame({"interval": pint}, index=pint)
    return Dataset("toy_multiome", {
        "rna": Modality("rna", "rna_counts", sp.csr_matrix(rna), genes, gm),
        "atac": Modality("atac", "atac_counts", sp.csr_matrix(atac), pint, pm)},
        obs, stratified_split(y, n, seed), label="cell_type")


@pytest.fixture(scope="module")
def setup():
    ds = make_multiome()
    ctx = quick_context(ds)
    m = invoke("normalize_hvg", ctx, {"counts": data_artifact(ds, "rna")}, {"n_hvg": 200}).outputs["matrix"]
    rp = invoke("pca", ctx, {"matrix": m}, {"n_comps": 10}).outputs["embedding"]
    lsi = invoke("tfidf_lsi", ctx, {"counts": data_artifact(ds, "atac")}, {"n_comps": 10})
    return ds, ctx, rp, lsi


def test_schema():
    assert schema_problems(load_records()) == []


def test_qc(setup):
    ds, ctx, *_ = setup
    r = invoke("qc_metrics", ctx, {"counts": data_artifact(ds, "rna")})
    assert r.outputs["scores"].data.shape == (ds.n,)
    assert "mito_frac" in r.outputs["table"].data and 0 <= r.metrics["frac_outliers"] <= 1
    assert r.figures


def test_representations(setup):
    ds, ctx, rp, lsi = setup
    assert rp.data.shape == (ds.n, 10)
    z = lsi.outputs["embedding"].data
    assert z.shape[0] == ds.n and z.shape[1] in (9, 10)
    assert "depth_r_comp1" in lsi.metrics
    f = invoke("concat_fusion", ctx, {"a": rp, "b": lsi.outputs["embedding"]}, {"n_comps": 8})
    assert f.outputs["embedding"].data.shape == (ds.n, 8)


@pytest.mark.slow   # muon's WNN re-JIT-compiles its pynndescent metric on every call (~30-60 s)
def test_wnn(setup):
    ds, ctx, rp, lsi = setup
    w = invoke("wnn", ctx, {"a": rp, "b": lsi.outputs["embedding"]}, {"k": 10, "n_multineighbors": 50})
    G = w.outputs["graph"].data
    assert G.shape == (ds.n, ds.n) and abs(G - G.T).max() < 1e-6
    assert 0 <= w.metrics["mean_weight_a"] <= 1
    lab = invoke("leiden", ctx, {"graph": w.outputs["graph"]}, {"resolution": 0.3}).outputs["labels"]
    assert invoke("label_audit", ctx, {"labels": lab}).metrics["ari"] > 0.8


def test_leiden_annotation_audit(setup):
    ds, ctx, rp, lsi = setup
    g = invoke("knn_graph", ctx, {"embedding": rp}, {"k": 10}).outputs["graph"]
    lab = invoke("leiden", ctx, {"graph": g}, {"resolution": 0.3}).outputs["labels"]
    a = invoke("label_audit", ctx, {"labels": lab})
    assert a.metrics["ari"] > 0.8
    ann = invoke("marker_annotation", ctx, {"counts": data_artifact(ds, "rna"), "labels": lab})
    assert ann.outputs["labels"].meta["kind"] == "annotation"
    au = invoke("label_audit", ctx, {"labels": ann.outputs["labels"]})
    assert au.metrics["accuracy_lineage"] > 0.9


def test_markers(setup):
    ds, ctx, *_ = setup
    lab = Artifact("labels", ds.labels(), {"kind": "cluster"})
    r = invoke("markers", ctx, {"counts": data_artifact(ds, "rna"), "labels": lab}, {"n_top": 5})
    t = r.outputs["table"].data
    assert r.metrics["n_groups"] == 3
    top_nk = set(t[t["group"] == "NK"]["feature"])
    assert top_nk & set(TYPES["NK"])
    assert any("single sample" in n for n in r.notes)
    ra = invoke("markers", ctx, {"counts": data_artifact(ds, "atac"), "labels": lab}, {"n_top": 5})
    assert ra.metrics["n_groups"] == 3


def test_peak_gene_links(setup):
    ds, ctx, rp, _ = setup
    r = invoke("peak_gene_links", ctx, {"rna": data_artifact(ds, "rna"), "atac": data_artifact(ds, "atac"),
                                         "embedding": rp},
               {"genes": TYPES["NK"] + TYPES["B naive"], "metacell_size": 10, "n_null": 100})
    t = r.outputs["table"].data
    assert set(t.columns) >= {"gene", "peak", "distance", "r", "p", "fdr"}
    assert r.metrics["n_pairs_tested"] > 0


def test_graph_compare(setup):
    ds, ctx, rp, lsi = setup
    z = lsi.outputs["embedding"]
    r = invoke("graph_compare", ctx, {"candidates": {"rna": rp, "atac": z}, "rna": rp, "atac": z,
                                      "counts": data_artifact(ds, "rna")}, {"k": 10, "n_subsamples": 2})
    pc = r.metrics["per_candidate"]
    assert set(pc) == {"rna", "atac"}
    assert pc["rna"]["modality_agreement_rna"] > pc["atac"]["modality_agreement_rna"]
    assert set(r.metrics["higher_is_better"]) >= {"stability_ari", "balanced_agreement", "marker_coherence",
                                                  "heldout_modality_r2"}


def test_harmonize():
    types = load_panel("pbmc")
    assert harmonize_name("CD8 TEM_1", types) == "CD8 memory T"
    assert harmonize_name("Intermediate B", types) == "B"
    assert harmonize_name("CD14 Mono", types) == "CD14 mono"
    assert harmonize_name("NK", types) == "NK"
    assert harmonize_name("gdT", types) == "gdT"
    assert harmonize_name("whatever", types) is None
