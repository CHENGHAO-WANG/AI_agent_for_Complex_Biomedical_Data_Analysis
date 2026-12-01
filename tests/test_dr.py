"""Dimension-reduction family (bioagent.tools.dr) on the synthetic dataset."""

import numpy as np
import pytest

from bioagent.core import Artifact, ToolError
from bioagent.data import make_synthetic
from bioagent.invoke import data_artifact, invoke, quick_context
from bioagent.registry import load_records, schema_problems


@pytest.fixture(scope="module")
def ds():
    return make_synthetic(0)


@pytest.fixture()
def ctx(ds):
    return quick_context(ds)


def _roll(n, seed=0):
    from sklearn.datasets import make_swiss_roll

    return Artifact("embedding", make_swiss_roll(n, noise=0.05, random_state=seed)[0].astype(np.float32), {})


def test_records_valid():
    recs = load_records()
    assert schema_problems(recs) == []
    for i in ("umap", "tsne", "pacmap", "phate", "mds", "isomap", "kernel_pca", "laplacian_eigenmaps",
              "diffusion_map", "viz_rank", "viz_plot"):
        assert recs[i]["module"] == "bioagent.tools.dr" and recs[i]["heritage"] == "dr"
    assert "pca" not in {i for i, r in recs.items() if r["module"] == "bioagent.tools.dr"}


@pytest.mark.parametrize("tool,params", [("pacmap", {}), ("tsne", {"n_iter": 100}), ("mds", {})])
def test_viz_methods(ds, ctx, tool, params):
    r = invoke(tool, ctx, {"embedding": data_artifact(ds, "m1")}, params)
    V = r.outputs["viz2d"]
    assert V.type == "viz2d" and V.data.shape == (ds.n, 2) and np.isfinite(V.data).all()


def test_tsne_refuses_large_perplexity(ds, ctx):
    with pytest.raises(ToolError, match="perplexity"):
        invoke("tsne", ctx, {"embedding": data_artifact(ds, "m1")}, {"perplexity": 300})


def test_analytical_output_when_more_components(ds, ctx):
    r = invoke("kernel_pca", ctx, {"embedding": data_artifact(ds, "m1")}, {"n_components": 6})
    assert list(r.outputs) == ["embedding"] and r.outputs["embedding"].data.shape == (ds.n, 6)
    r = invoke("diffusion_map", ctx, {"embedding": data_artifact(ds, "m1")}, {})
    assert list(r.outputs) == ["viz2d"] and r.outputs["viz2d"].data.shape == (ds.n, 2)


def test_spectral_on_connected_manifold(ds, ctx):
    roll = _roll(ds.n)
    for tool in ("isomap", "laplacian_eigenmaps"):
        r = invoke(tool, ctx, {"embedding": roll}, {"n_components": 3})
        Z = r.outputs["embedding"].data
        assert Z.shape == (ds.n, 3) and np.isfinite(Z).all()
        assert r.metrics["n_fit"] == len(ctx.train_idx)


def test_disconnected_graph_refused(ds, ctx):
    with pytest.raises(ToolError, match="disconnected"):
        invoke("isomap", ctx, {"embedding": data_artifact(ds, "m2")}, {})


def test_viz_rank_and_plot(ds, ctx):
    X = data_artifact(ds, "m1")
    pac = invoke("pacmap", ctx, {"embedding": X}).outputs["viz2d"]
    rnd = Artifact("viz2d", np.random.default_rng(0).normal(size=(ds.n, 2)).astype(np.float32), {"method": "random"})
    lab = Artifact("labels", ds.labels(), {"kind": "annotation"})
    r = invoke("viz_rank", ctx, {"candidates": {"pacmap": pac, "random": rnd}, "reference": X, "color": lab},
               {"max_points": 400})
    pc = r.metrics["per_candidate"]
    for m in ("trustworthiness", "continuity", "knn_preservation", "distance_spearman"):
        assert r.metrics["higher_is_better"][m] is True
        assert pc["pacmap"][m] > pc["random"][m]
    assert r.metrics["n_scored"] == 400
    assert (ctx.run_path / r.figures[0]).exists()
    # colours are display-only: metrics unchanged without them
    r2 = invoke("viz_rank", ctx, {"candidates": {"pacmap": pac, "random": rnd}, "reference": X},
                {"max_points": 400})
    assert r2.metrics["per_candidate"] == pc
    sc = Artifact("scores", np.arange(ds.n, dtype=float), {"method": "index"})
    r3 = invoke("viz_plot", ctx, {"viz2d": pac, "color": lab, "scores": sc})
    assert (ctx.run_path / r3.figures[0]).exists() and r3.metrics["n_points"] == ds.n
