"""Data profile and analytical-challenge detectors.

The profile describes the dataset (modalities, sizes, sparsity, labels, splits). Detectors then turn
profile numbers into *challenges*: each challenge cites the evidence keys and thresholds that
triggered it, states its implication and the remedies (tool ids or plan modifiers). Challenges modify
the plan (they are not goals); the plan must address or explicitly dismiss each one.

Detectors are deterministic so the same data always yields the same challenge list; the agent's job
is to interpret them in light of the objective.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .data import Dataset, profile_dataset
from .registry import facts


def _challenge(cid: str, severity: str, evidence: list[tuple[str, float, float | str]], implication: str,
               remedies: list[str], modality: str | None = None) -> dict:
    c = {"id": cid if modality is None else f"{cid}__{modality}", "kind": cid, "severity": severity,
         "evidence": [{"key": k, "value": v, "threshold": t} for k, v, t in evidence],
         "implication": implication, "remedies": remedies}
    if modality:
        c["modality"] = modality
    # convenience fields for evidence keys like challenge.<id>.value
    c["value"] = evidence[0][1] if evidence else None
    return c


def _atac_depth_r(X: sp.csr_matrix, seed: int = 0, n: int = 2000) -> float:
    """|corr| between log depth and the first LSI component on a cell subsample: a large value means
    the first component mostly encodes sequencing depth (the usual reason to drop it)."""
    from sklearn.decomposition import TruncatedSVD

    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=min(n, X.shape[0]), replace=False)
    B = (X[idx] > 0).astype(np.float32)
    keep = np.argsort(-np.asarray(B.sum(0)).ravel())[:20000]
    B = B[:, keep]
    tf = sp.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), 1)) @ B
    idf = np.log1p(B.shape[0] / np.maximum(np.asarray(B.sum(0)).ravel(), 1))
    T = sp.csr_matrix(tf @ sp.diags(idf))
    T.data = np.log1p(T.data * 1e4)
    comp = TruncatedSVD(2, random_state=seed).fit_transform(T)[:, 0]
    depth = np.log1p(np.asarray(X[idx].sum(1)).ravel())
    return float(abs(np.corrcoef(comp, depth)[0, 1]))


def detect_challenges(ds: Dataset, prof: dict, f: dict) -> list[dict]:
    out: list[dict] = []
    mods = prof["modalities"]
    n = prof["n_samples"]
    for name, d in mods.items():
        base = f"profile.modalities.{name}"
        if d["kind"] in ("rna_counts", "atac_counts", "numeric"):
            if d.get("fraction_zero", 0) > 0.9:
                out.append(_challenge(
                    "high_sparsity", "high", [(f"{base}.fraction_zero", d["fraction_zero"], 0.9)],
                    f"{name} is {d['fraction_zero']:.1%} zeros: Euclidean methods on raw values are dominated by "
                    "depth and dropout; use count-aware or TF-IDF/LSI representations.",
                    ["tfidf_lsi" if d["kind"] == "atac_counts" else "normalize_hvg", "scvi_encode"], name))
            p = d.get("n_features", 0)
            if p > 2000 or p > n:
                out.append(_challenge(
                    "high_dimensional", "medium", [(f"{base}.n_features", p, "max(2000, n_samples)")],
                    f"{name} has {p} features for {n} samples: select features and reduce dimension before "
                    "clustering, density models or classifiers.", ["normalize_hvg", "pca", "tfidf_lsi"], name))
            q = d.get("counts_per_sample_q05_q95")
            if q and q[0] > 0 and q[1] / q[0] > 8:
                out.append(_challenge(
                    "library_size_heterogeneity", "medium",
                    [(f"{base}.depth_ratio_q95_q05", round(q[1] / q[0], 2), 8)],
                    f"{name} depth varies {q[1] / q[0]:.1f}-fold between the 5th and 95th percentile: normalize "
                    "for depth and check that leading components are not depth.", ["normalize_hvg", "tfidf_lsi",
                                                                                     "qc_metrics"], name))
                d["depth_ratio_q95_q05"] = round(q[1] / q[0], 2)
            if d.get("missing_fraction", 0) > 0:
                out.append(_challenge(
                    "missing_values", "high", [(f"{base}.missing_fraction", d["missing_fraction"], 0)],
                    f"{name} has missing values: impute (glue transform) or drop features before analysis.",
                    ["custom:transform"], name))
        if d["kind"] == "atac_counts" and "lsi_comp1_depth_abs_r" in d:
            if d["lsi_comp1_depth_abs_r"] > 0.7:
                out.append(_challenge(
                    "atac_depth_confound", "high", [(f"{base}.lsi_comp1_depth_abs_r", d["lsi_comp1_depth_abs_r"], 0.7)],
                    "The first LSI component tracks sequencing depth; drop it before integration and clustering.",
                    ["tfidf_lsi(drop_first=auto)"], name))
        if d["kind"] in ("image", "text"):
            out.append(_challenge(
                "unstructured_modality", "medium", [(f"{base}.kind", d["kind"], "image|text")],
                f"{name} is raw {d['kind']} data: analyse it through a pretrained encoder's embeddings; generative "
                "and density models run on those embeddings, never on pixels.", ["clip_encode"], name))
        if d["kind"] == "text" and d.get("words_q95", 0) > 200:
            out.append(_challenge(
                "long_text", "low", [(f"{base}.words_q95", d["words_q95"], 200)],
                "Many texts exceed the text encoder's context and will be truncated.", ["clip_encode"], name))
    if f["paired"]:
        out.append(_challenge(
            "paired_multimodal", "info", [("profile.n_modalities", len(mods), 2)],
            "Modalities are measured on the same samples: integration can be compared against each single "
            "modality, and pairing gives free ground truth for cross-modal retrieval and discordance.",
            ["concat_fusion", "wnn", "cca_align", "contrastive_align", "graph_compare", "retrieval_compare"]))
    if not f["batch"]:
        out.append(_challenge(
            "single_batch", "info", [("profile.n_batches", prof.get("n_batches", 1), 1)],
            "No batch/donor structure is recorded: batch harmonization is not applicable and batch effects are not "
            "assessable (not shown to be absent); per-sample tests treat samples from one source as replicates, so "
            "p-values are descriptive only.", []))
    if prof.get("labeled"):
        r = prof.get("imbalance_ratio_max_over_min", 1)
        if r > 10:
            out.append(_challenge(
                "class_imbalance", "medium", [("profile.imbalance_ratio_max_over_min", r, 10)],
                "Classes are strongly imbalanced: report macro-F1 / balanced accuracy and per-class F1; consider "
                "class weights; augmentation only as a pre-registered ablation.", ["classify", "augment_ablation"]))
        counts = prof.get("class_counts_train", {})
        rare = [c for c, k in counts.items() if k < 30]
        if rare:
            out.append(_challenge(
                "rare_classes", "medium", [("profile.n_rare_classes", len(rare), "train count < 30")],
                f"{len(rare)} classes have fewer than 30 training samples ({', '.join(rare[:6])}): their metrics are "
                "noisy; clustering may merge them.", ["classify", "augment_ablation"]))
                # (n_rare_classes is stored in the profile below)
        prof["n_rare_classes"] = len(rare)
        if prof.get("label_in_text_fraction", 0) > 0.3:
            out.append(_challenge(
                "label_text_leakage", "high", [("profile.label_in_text_fraction", prof["label_in_text_fraction"], 0.3)],
                "The label name appears in many texts: predicting the label from text measures keyword detection. "
                "Predict from the other modality only, and never select clusters on text before testing text terms.",
                ["classify (image view only)"]))
        out.append(_challenge(
            "reference_labels_available", "info", [("profile.n_classes", prof.get("n_classes"), ">0")],
            f"Reference labels ({prof.get('label_column')}) exist. They are audit-only: never used to choose methods "
            "in unsupervised goals; prediction tasks fit on the training split only.", ["label_audit"]))
    else:
        out.append(_challenge(
            "unlabeled", "info", [("profile.labeled", False, True)],
            "No reference labels: evaluation must be label-free (stability, neighbourhood agreement, held-out "
            "modality prediction, stress tests); prediction tasks are not available.", []))
    if n < 300:
        out.append(_challenge(
            "small_n", "high", [("profile.n_samples", n, 300)],
            "Few samples: prefer linear methods and baselines; skip deep generative and contrastive training.",
            ["pca", "ppca_encode", "cca_align"]))
    if ds.meta.get("pretraining_overlap"):
        out.append(_challenge(
            "pretraining_overlap", "medium", [("profile.meta.pretraining_overlap", ds.meta["pretraining_overlap"], "")],
            "The pretrained encoder may have seen these samples: frozen-encoder results can be optimistic; report it "
            "as a limitation.", []))
    return out


def build_profile(ds: Dataset, seed: int = 0) -> dict:
    prof = profile_dataset(ds)
    f = facts(ds)
    prof["facts"] = f
    prof["n_modalities"] = len(ds.modalities)
    bc = ds.meta.get("batch_column")
    prof["n_batches"] = int(ds.obs[bc].nunique()) if bc else 1
    for name, m in ds.modalities.items():
        d = prof["modalities"][name]
        if m.kind in ("numeric",) and not sp.issparse(m.X):
            d["missing_fraction"] = round(float(np.isnan(np.asarray(m.X, float)).mean()), 4)
        if m.kind == "atac_counts":
            d["lsi_comp1_depth_abs_r"] = round(_atac_depth_r(sp.csr_matrix(m.X), seed), 4)
        if m.feature_meta is not None and "interval" in m.feature_meta.columns:
            d["has_intervals"] = True
    y = ds.labels()
    texts = next((m.X for m in ds.modalities.values() if m.kind == "text"), None)
    if y is not None and texts is not None:
        # fraction of samples whose label word (or a common alias) appears in its text
        alias = {"X-ray": ["x-ray", "radiograph"], "CT": [" ct ", "computed tomography", " ct,", " ct."],
                 "MRI": ["mri", "magnetic resonance"], "Ultrasound": ["ultrasound", "sonograph", "ultrasonograph"],
                 "Angiography": ["angiogra"], "PET": ["pet", "positron"], "PET/CT": ["pet"]}
        hit = [any(a in f" {t.lower()} " for a in alias.get(lab, [lab.lower()])) for lab, t in zip(y, texts)]
        prof["label_in_text_fraction"] = round(float(np.mean(hit)), 4)
    prof["challenges"] = detect_challenges(ds, prof, f)
    return prof
