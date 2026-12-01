"""Tests for the generative-model family (bioagent.tools.gen) on small synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from bioagent.core import Artifact, ToolError
from bioagent.data import Dataset, Modality, make_synthetic, stratified_split
from bioagent.invoke import invoke, quick_context
from bioagent.registry import load_records, load_tools, schema_problems
from bioagent.tools import gen


@pytest.fixture(scope="module")
def ds():
    return make_synthetic(0)


@pytest.fixture(scope="module")
def emb(ds):
    return gen._smoke_embedding(ds, None)


def test_records_and_functions_agree():
    recs = {i: r for i, r in load_records().items() if r["module"] == "bioagent.tools.gen"}
    assert schema_problems(load_records()) == []
    tools = load_tools()
    assert set(recs) == set(gen.SMOKE)
    for i in recs:
        assert i in tools


def test_ppca_likelihood_matches_scipy():
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6)) @ rng.normal(size=(6, 6))
    m = gen.PPCA(3).fit(X)
    C = m.W @ m.W.T + m.sigma2 * np.eye(6)
    ref = multivariate_normal(m.mu, C).logpdf(X[:5])
    assert np.allclose(m.log_likelihood(X[:5]), ref)


@pytest.mark.parametrize("tid,params", [("knn_score", {}), ("ppca_score", {}), ("vae_score", {"epochs": 5}),
                                        ("flow_score", {"epochs": 5})])
def test_scorers(ds, emb, tid, params):
    ctx = quick_context(ds, step_id=tid)
    r = invoke(tid, ctx, {"embedding": emb}, params)
    s = r.outputs["scores"].data
    assert s.shape == (ds.n,) and np.isfinite(s).all()
    # Feature-wise permuted rows of correlated features are off-manifold: every scorer should notice
    assert r.metrics["stress_auroc"] > 0.7
    assert r.metrics["stress_n_injected"] >= 5
    assert (ctx.run_path / r.figures[0]).exists()


def test_qc_spearman_reported(ds, emb):
    ctx = quick_context(ds)
    first = invoke("knn_score", ctx, {"embedding": emb}).outputs["scores"]
    assert "qc_spearman" not in invoke("ppca_score", ctx, {"embedding": emb}).metrics
    qc = Artifact("scores", first.data + np.random.default_rng(0).normal(0, 0.01, ds.n), {"method": "test_qc"})
    r = invoke("knn_score", ctx, {"embedding": emb, "qc": qc})
    assert r.metrics["qc_spearman"] > 0.9


@pytest.mark.parametrize("tid,params,dim", [("ppca_encode", {"n_components": 4}, 4),
                                            ("cvae_encode", {"epochs": 3, "latent_dim": 6}, 6)])
def test_encoders(ds, emb, tid, params, dim):
    r = invoke(tid, quick_context(ds), {"embedding": emb}, params)
    Z = r.outputs["embedding"].data
    assert Z.shape == (ds.n, dim) and np.isfinite(Z).all()


def test_rejects_high_dimensional_input(ds):
    big = Artifact("embedding", np.zeros((ds.n, 2000), np.float32))
    with pytest.raises(ToolError, match="low-dimensional"):
        invoke("ppca_score", quick_context(ds), {"embedding": big})


def test_augment_ablation_ppca(ds, emb):
    ctx = quick_context(ds)
    r = invoke("augment_ablation", ctx, {"embedding": emb},
               {"generator": "ppca", "target_classes": "c1", "n_per_class": 60, "n_seeds": 2})
    m = r.metrics
    assert m["seeds_completed"] == 2 and m["n_synthetic_per_seed"] == 60
    for k in ("delta_macro_f1_mean", "delta_minority_f1_mean", "synthetic_mmd_mean", "synthetic_c2st_auroc_mean"):
        assert m[k] is not None
    assert isinstance(r.outputs["table"].data, pd.DataFrame)


def test_synthesize_ppca_writes_samples(ds, emb):
    ctx = quick_context(ds, step_id="syn")
    r = invoke("synthesize", ctx, {"embedding": emb}, {"generator": "ppca", "n": 200})
    S = np.load(ctx.run_path / "artifacts" / "syn_synthetic.npy")
    assert S.shape == (200, emb.data.shape[1])
    assert 0 <= r.metrics["c2st_auroc"] <= 1 and r.metrics["coverage"] > 0


def test_unknown_generator(ds, emb):
    with pytest.raises(ToolError, match="unknown generator"):
        invoke("synthesize", quick_context(ds), {"embedding": emb}, {"generator": "vqvae"})


@pytest.mark.slow
@pytest.mark.parametrize("g", ["cvae", "gan", "flow", "ddpm", "tvae", "ctgan"])
def test_generators_sample(ds, emb, g):
    r = invoke("augment_ablation", quick_context(ds), {"embedding": emb},
               {"generator": g, "target_classes": "c0", "n_per_class": 40, "n_seeds": 1, "epochs": 3})
    assert r.metrics["seeds_completed"] == 1


@pytest.mark.slow
def test_gplvm_encode(ds, emb):
    r = invoke("gplvm_encode", quick_context(ds), {"embedding": emb}, {"epochs": 2, "latent_dim": 3})
    assert r.outputs["embedding"].data.shape == (ds.n, 3)


def _count_dataset(seed=0, n=400, g=300, k=3):
    """Small negative-binomial count dataset with three cell types."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    prof = rng.gamma(0.5, 1.0, (k, g))
    prof /= prof.sum(1, keepdims=True)
    lib = rng.lognormal(7, 0.3, n)
    X = rng.poisson(rng.gamma(2.0, prof[y] * lib[:, None] / 2.0)).astype(np.float32)
    obs = pd.DataFrame({"cell_type": [f"t{i}" for i in y]}, index=[f"c{i}" for i in range(n)])
    return Dataset("counts_test", {"rna": Modality("rna", "rna_counts", sp.csr_matrix(X), [f"g{j}" for j in range(g)])},
                   obs, stratified_split(obs["cell_type"].to_numpy(), n, seed), label="cell_type")


@pytest.mark.slow
def test_scvi_score_and_scanvi():
    from bioagent.invoke import data_artifact

    cds = _count_dataset()
    counts = {"counts": data_artifact(cds, "rna")}
    r = invoke("scvi_score", quick_context(cds), counts, {"n_hvg": 200, "max_epochs": 5})
    assert r.outputs["scores"].data.shape == (cds.n,)
    r = invoke("scanvi_transfer", quick_context(cds), counts, {"n_hvg": 200, "max_epochs": 5, "scanvi_epochs": 3})
    assert r.outputs["labels"].data.shape == (cds.n,)
    assert "test_macro_f1" in r.metrics


def test_scvi_rejects_non_rna(ds):
    m = Artifact("counts", sp.csr_matrix(np.ones((ds.n, 5))), {"kind": "atac_counts"})
    with pytest.raises(ToolError, match="RNA counts"):
        invoke("scvi_encode", quick_context(ds), {"counts": m})
