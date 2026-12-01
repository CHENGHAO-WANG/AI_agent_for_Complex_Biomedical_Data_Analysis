"""Representation-learning family (bioagent.tools.mmrl_methods) on the synthetic dataset."""

import numpy as np
import pytest

from bioagent.core import Artifact, ToolError
from bioagent.data import make_synthetic
from bioagent.invoke import data_artifact, invoke, quick_context
from bioagent.registry import load_records, schema_problems

FAST = {"epochs": 4, "hidden": 64, "batch_size": 128}


@pytest.fixture(scope="module")
def ds():
    return make_synthetic(0)


@pytest.fixture()
def ctx(ds):
    return quick_context(ds)


def _emb(ds, m):
    return Artifact("embedding", ds.modalities[m].X, {"modality": m})


def test_records_valid():
    recs = load_records()
    assert schema_problems(recs) == []
    for i in ("pls", "sir", "save", "spca", "nca"):
        assert recs[i]["uses_labels"] is True and "labels" in recs[i]["requires"]
    for i in ("simclr", "moco", "byol", "simsiam", "mae", "gcn", "gat", "cpca", "dcca", "mvae_fusion"):
        assert recs[i]["uses_labels"] is False
    assert recs["gcn"]["transductive"] is True


@pytest.mark.parametrize("tool", ["simclr", "moco", "byol", "simsiam", "mae"])
def test_ssl(ds, ctx, tool):
    r = invoke(tool, ctx, {"embedding": data_artifact(ds, "m1")}, {**FAST, "d": 8})
    Z = r.outputs["embedding"].data
    assert Z.shape == (ds.n, 8) and np.isfinite(Z).all()
    assert r.metrics["epochs_run"] <= 4 and r.metrics["final_val_loss"] is not None


def test_ssl_respects_deadline(ds):
    ctx = quick_context(ds, seconds=0.0)
    r = invoke("simclr", ctx, {"embedding": data_artifact(ds, "m1")}, {**FAST, "epochs": 50})
    assert r.metrics["stopped_by_budget"] is True and r.metrics["epochs_run"] == 1


@pytest.mark.parametrize("tool", ["pls", "sir", "save", "spca", "nca"])
def test_supervised(ds, ctx, tool):
    r = invoke(tool, ctx, {"embedding": _emb(ds, "m1")}, {"d": 2})
    assert r.outputs["embedding"].data.shape == (ds.n, 2)
    assert r.metrics["n_train_labelled"] == len(ctx.train_idx)


def test_supervised_ignores_heldout_labels(ds, ctx):
    """Changing validation/test labels must not change a supervised fit."""
    a = invoke("pls", ctx, {"embedding": _emb(ds, "m1")}, {"d": 2}).outputs["embedding"].data
    ds2 = make_synthetic(0)
    held = np.concatenate([ds2.idx("val"), ds2.idx("test")])
    ds2.obs.loc[ds2.obs.index[held], "label"] = "c0"
    b = invoke("pls", quick_context(ds2), {"embedding": _emb(ds2, "m1")}, {"d": 2}).outputs["embedding"].data
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tool,params", [("cpca", {"d": 3}), ("pcpca", {"d": 3}), ("clvm", {"epochs": 30, "d_fg": 3})])
def test_contrastive(ds, ctx, tool, params):
    r = invoke(tool, ctx, {"embedding": _emb(ds, "m1")}, params)
    assert r.outputs["embedding"].data.shape == (ds.n, 3)


def test_contrastive_needs_groups(ds):
    ds2 = make_synthetic(0)
    ds2.group = None
    with pytest.raises(ToolError, match="group"):
        invoke("cpca", quick_context(ds2), {"embedding": _emb(ds2, "m1")}, {})


@pytest.mark.parametrize("tool", ["gcn", "gat"])
def test_graph(ds, ctx, tool):
    r = invoke(tool, ctx, {"embedding": _emb(ds, "m1")}, {"epochs": 10, "d": 8})
    assert r.outputs["embedding"].data.shape == (ds.n, 8) and r.metrics["n_edges"] > 0


@pytest.mark.parametrize("tool", ["dcca", "clip_fusion", "vicreg_fusion", "barlow_fusion", "mvae_fusion"])
def test_fusion(ds, ctx, tool):
    r = invoke(tool, ctx, {"a": _emb(ds, "m1"), "b": _emb(ds, "m2")}, {**FAST, "d": 8})
    P, E = r.outputs["paired_embedding"], r.outputs["embedding"]
    assert P.data["a"].shape == P.data["b"].shape == (ds.n, 8)
    assert E.data.shape == (ds.n, 8) and P.meta["modalities"] == ["m1", "m2"]
    if tool != "mvae_fusion":   # fused = mean of the aligned views
        np.testing.assert_allclose(E.data, (P.data["a"] + P.data["b"]) / 2, rtol=1e-4, atol=1e-5)


def test_fusion_row_mismatch(ds, ctx):
    short = Artifact("embedding", ds.modalities["m2"].X[:100], {"modality": "m2"})
    with pytest.raises(ToolError, match="rows"):
        invoke("dcca", ctx, {"a": _emb(ds, "m1"), "b": short}, FAST)
