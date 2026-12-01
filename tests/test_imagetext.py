"""Tests of the image-text and prediction tool families on tiny synthetic image/caption data."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from bioagent.core import Artifact
from bioagent.data import Dataset, Modality, make_synthetic
from bioagent.invoke import data_artifact, invoke, quick_context

COLORS = {"red": (220, 30, 30), "green": (30, 200, 40), "blue": (30, 40, 220)}
SHAPES = ["round lesion", "linear fracture", "cystic mass"]


def _jpeg(rgb, seed) -> bytes:
    from PIL import Image

    rng = np.random.default_rng(seed)
    a = np.clip(np.array(rgb)[None, None, :] + rng.normal(0, 20, (32, 32, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def ds():
    """90 image-caption pairs (60/15/15): color drives both the image and a caption word."""
    rng = np.random.default_rng(0)
    cols = list(COLORS)
    c = rng.integers(0, 3, 90)
    s = rng.integers(0, 3, 90)
    imgs = [_jpeg(COLORS[cols[ci]], i) for i, ci in enumerate(c)]
    caps = [f"CT image shows a {cols[ci]} {SHAPES[si]} in the liver, case {i}" for i, (ci, si) in enumerate(zip(c, s))]
    split = np.array(["train"] * 60 + ["val"] * 15 + ["test"] * 15)
    obs = pd.DataFrame({"color": [cols[ci] for ci in c]}, index=[f"p{i}" for i in range(90)])
    return Dataset("toy", {"image": Modality("image", "image", imgs), "text": Modality("text", "text", caps)},
                   obs, split, label="color")


@pytest.fixture(scope="module")
def paired(ds):
    """A synthetic paired embedding with a shared signal (true partner is close in both views)."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(ds.n, 8))
    P = rng.normal(size=(8, 24))
    A = z @ P + 0.5 * rng.normal(size=(ds.n, 24))
    B = z @ P + 0.5 * rng.normal(size=(ds.n, 24))
    return Artifact("paired_embedding", {"a": A.astype(np.float32), "b": B.astype(np.float32)},
                    {"modalities": ["image", "text"], "method": "toy"})


def test_pair_ranks_pessimistic():
    from bioagent.tools.imagetext import pair_ranks

    assert pair_ranks(np.ones((4, 4))).tolist() == [3, 3, 3, 3]
    assert pair_ranks(np.eye(4)).tolist() == [0, 0, 0, 0]


def test_view_and_align(ds, paired):
    ctx = quick_context(ds)
    v = invoke("view", ctx, {"paired_embedding": paired}, {"which": "concat"}).outputs["embedding"]
    assert v.data.shape == (ds.n, 48)
    c = invoke("cca_align", ctx, {"paired_embedding": paired}, {"d": 6})
    assert c.outputs["paired_embedding"].data["a"].shape == (ds.n, 6)
    assert c.metrics["canon_corr_1"] > 0.8
    r = invoke("contrastive_align", ctx, {"paired_embedding": paired}, {"epochs": 5, "batch_size": 32})
    assert r.outputs["paired_embedding"].data["b"].shape == (ds.n, 24)
    assert r.metrics["val_loss_best"] <= r.metrics["val_loss_init"]


def test_retrieval(ds, paired):
    ctx = quick_context(ds)
    rng = np.random.default_rng(2)
    noise = Artifact("paired_embedding", {"a": rng.normal(size=(ds.n, 5)), "b": rng.normal(size=(ds.n, 5))}, {})
    res = invoke("retrieval_compare", ctx, {"candidates": {"signal": paired, "noise": noise}})
    pc = res.metrics["per_candidate"]
    assert pc["signal"]["mean_r10"] > pc["noise"]["mean_r10"]
    assert res.metrics["random_r10"] == round(10 / 15, 4)
    assert (ctx.run_path / res.figures[0]).exists()
    t = invoke("retrieval_test", ctx, {"paired_embedding": paired})
    assert t.metrics["mean_r10"] > t.metrics["null_mean_r10"]
    assert len(t.outputs["table"].data) == 5
    assert t.figures and (ctx.run_path / t.figures[0]).exists()


def test_near_duplicates_and_discordance(ds, paired):
    ctx = quick_context(ds)
    A = paired.data["a"].copy()
    A[ds.idx("test")[0]] = A[ds.idx("train")[0]]   # plant one leaked test item
    res = invoke("near_duplicates", ctx, {"embedding": Artifact("embedding", A, {}),
                                          "texts": data_artifact(ds, "text")})
    assert res.metrics["test_near_dup_n"] >= 1
    assert res.metrics["test_exact_dup_captions"] == 0
    d = invoke("pair_discordance", ctx, {"paired_embedding": paired}, {"stress_frac": 0.3})
    assert d.outputs["scores"].data.shape == (ds.n,)
    assert d.metrics["stress_auroc"] > 0.7
    dz = invoke("pair_discordance", ctx, {"paired_embedding": paired}, {"method": "zscore", "stress_frac": 0.3})
    assert np.isfinite(dz.outputs["scores"].data).all()


def test_topics_enrichment_agreement(ds):
    ctx = quick_context(ds)
    tm = invoke("topic_model", ctx, {"texts": data_artifact(ds, "text")}, {"n_topics": 3, "min_df": 2})
    lab = tm.outputs["labels"].data
    assert lab.shape == (ds.n,) and len(tm.outputs["table"].data) == 3
    groups = Artifact("labels", ds.obs["color"].to_numpy().astype(str), {"kind": "cluster", "method": "color"})
    te = invoke("term_enrichment", ctx, {"texts": data_artifact(ds, "text"), "labels": groups}, {"min_df": 2})
    tab = te.outputs["table"].data
    # each color group's top term is its own color word
    for g in COLORS:
        assert tab[tab.group == g].iloc[0]["term"].startswith(g)
    ag = invoke("cluster_topic_agreement", ctx, {"a": groups, "b": groups})
    assert ag.metrics["nmi"] == 1.0 and ag.metrics["ari"] == 1.0


def test_classify():
    ds = make_synthetic(0, n=300)
    ctx = quick_context(ds)
    E = Artifact("embedding", ds.modalities["m1"].X, {"method": "m1"})
    for model in ("logreg", "knn"):
        r = invoke("classify", ctx, {"embedding": E}, {"model": model})
        assert r.outputs["labels"].data.shape == (ds.n,)
        assert r.metrics["test_macro_f1"] > r.metrics["majority_test_macro_f1"]
        assert "cv_macro_f1_mean" in r.metrics
    noise = Artifact("embedding", np.random.default_rng(0).normal(size=(ds.n, 5)), {})
    c = invoke("classify_compare", ctx, {"candidates": {"m1": E, "noise": noise}})
    pc = c.metrics["per_candidate"]
    assert pc["m1"]["val_macro_f1"] > pc["noise"]["val_macro_f1"]


@pytest.mark.slow
def test_clip_encode(ds):
    ctx = quick_context(ds)
    ins = {"images": data_artifact(ds, "image"), "texts": data_artifact(ds, "text")}
    r = invoke("clip_encode", ctx, ins, {"encoder": "biomedclip"})
    pe = r.outputs["paired_embedding"]
    assert pe.data["a"].shape == (ds.n, 512) and pe.data["b"].shape == (ds.n, 512)
    assert set(r.outputs) == {"paired_embedding", "image", "text"}
    assert r.metrics["from_cache"] == 0
    again = invoke("clip_encode", ctx, {"texts": ins["texts"]}, {"encoder": "biomedclip"})
    assert again.metrics["from_cache"] == 1
    assert np.allclose(again.outputs["embedding"].data, pe.data["b"])
