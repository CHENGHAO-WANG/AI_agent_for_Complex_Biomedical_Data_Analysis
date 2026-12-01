"""Generic supervised prediction on any embedding: fit a classifier on the training split, evaluate on
validation and test, compare feature sets on validation. Labels come from the dataset's label column
(or another obs column via `label`); these tools declare `uses_labels: true`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import Artifact, ToolContext, ToolError, ToolResult, tool

MODELS = ("logreg", "knn", "rf", "mlp")


def _labels(ctx: ToolContext, label: str | None) -> tuple[np.ndarray, str]:
    """Reference labels as strings ('' = missing) and the column they came from."""
    if label:
        if label not in ctx.ds.obs.columns:
            raise ToolError(f"label column {label!r} not in obs columns {list(ctx.ds.obs.columns)}")
        col = ctx.ds.obs[label]
        y = col.astype(str).where(col.notna(), "").to_numpy()
        return y, label
    y = ctx.labels()
    if y is None:
        raise ToolError("the dataset has no label column; pass `label` naming an obs column")
    return np.asarray(y).astype(str), str(ctx.ds.label)


def make_model(model: str, seed: int, n_train: int):
    """A scikit-learn pipeline (standardization + classifier) for the named model."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if model == "logreg":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
    elif model == "knn":
        clf = KNeighborsClassifier(n_neighbors=min(15, max(1, n_train - 1)), metric="cosine", weights="distance")
    elif model == "rf":
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    elif model == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=n_train >= 50, max_iter=300,
                            random_state=seed)
    else:
        raise ToolError(f"unknown model {model!r}; choose from {MODELS}")
    return make_pipeline(StandardScaler(), clf)


def _prepare(ctx: ToolContext, E: Artifact, label: str | None, exclude_classes_below: int):
    """Features, labels, retained classes and the train/val/test rows restricted to retained classes."""
    if E.type != "embedding":
        raise ToolError("classify takes an `embedding`; take one view of a paired embedding with `view`")
    Z = np.asarray(E.data, np.float32)
    y, col = _labels(ctx, label)
    tr = ctx.train_idx[y[ctx.train_idx] != ""]
    vals, cnt = np.unique(y[tr], return_counts=True)
    classes = vals[cnt >= exclude_classes_below]
    if len(classes) < 2:
        raise ToolError(f"fewer than two classes with >= {exclude_classes_below} training samples in {col!r}; "
                        "lower exclude_classes_below or choose another label")
    keep = np.isin(y, classes)
    rows = {s: idx[keep[idx]] for s, idx in (("train", tr), ("val", ctx.val_idx), ("test", ctx.test_idx))}
    excluded = sorted(set(vals) - set(classes))
    return Z, y, col, classes, rows, excluded, keep


def _scores(y_true, pred, prefix: str) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    if not len(y_true):
        return {}
    return {f"{prefix}_macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
            f"{prefix}_accuracy": float(accuracy_score(y_true, pred))}


@tool("classify")
def classify(ctx: ToolContext, inputs: dict, model: str = "logreg", label: str | None = None,
             exclude_classes_below: int = 5, cv_folds: int = 5, **_) -> ToolResult:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    E = inputs["embedding"]
    Z, y, col, classes, rows, excluded, keep = _prepare(ctx, E, label, int(exclude_classes_below))
    tr, va, te = rows["train"], rows["val"], rows["test"]
    clf = make_model(model, ctx.seed, len(tr)).fit(Z[tr], y[tr])
    pred = clf.predict(Z).astype(str)
    m = {"n_classes": int(len(classes)), "n_train": int(len(tr))}
    m.update(_scores(y[va], pred[va], "val"))
    m.update(_scores(y[te], pred[te], "test"))
    # majority-class baseline (most frequent training class predicted everywhere)
    vals, cnt = np.unique(y[tr], return_counts=True)
    maj = vals[cnt.argmax()]
    for s, idx in (("val", va), ("test", te)):
        if len(idx):
            b = _scores(y[idx], np.full(len(idx), maj), s)
            m[f"majority_{s}_macro_f1"] = b[f"{s}_macro_f1"]
            m[f"majority_{s}_accuracy"] = b[f"{s}_accuracy"]
    # stratified k-fold CV on train (folds limited by the smallest retained class)
    k = int(min(cv_folds, cnt.min()))
    if k >= 2:
        cv = cross_val_score(make_model(model, ctx.seed, len(tr)), Z[tr], y[tr], scoring="f1_macro",
                             cv=StratifiedKFold(k, shuffle=True, random_state=ctx.seed))
        m["cv_macro_f1_mean"], m["cv_macro_f1_sd"] = float(cv.mean()), float(cv.std())
    m["n_excluded_classes"] = int(len(excluded))
    m["n_excluded_eval_samples"] = int(sum((~keep[idx]).sum() for idx in (ctx.val_idx, ctx.test_idx)))
    # per-class F1 and support
    tab = pd.DataFrame({"class": classes, "n_train": [int((y[tr] == c).sum()) for c in classes]})
    for s, idx in (("val", va), ("test", te)):
        tab[f"n_{s}"] = [int((y[idx] == c).sum()) for c in classes]
        tab[f"{s}_f1"] = (np.round(f1_score(y[idx], pred[idx], labels=classes, average=None, zero_division=0), 4)
                          if len(idx) else np.nan)
    figs = []
    ev, ev_name = (te, "test") if len(te) else (va, "validation")
    if len(ev):
        C = confusion_matrix(y[ev], pred[ev], labels=classes)
        R = C / np.maximum(C.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(1.6 + 0.55 * len(classes), 1.4 + 0.5 * len(classes)))
        im = ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if C[i, j]:
                    ax.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if R[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(classes)), classes, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(classes)), classes, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        fig.colorbar(im, ax=ax, label="row fraction", shrink=0.8)
        f1_ev = m.get(("test" if ev_name == "test" else "val") + "_macro_f1", float("nan"))
        ax.set_title(f"{model} on {E.meta.get('method', 'embedding')}\n{ev_name} macro-F1 {f1_ev:.3f}", fontsize=9)
        p = ctx.figure("confusion")
        fig.savefig(p, dpi=120, bbox_inches="tight")
        plt.close(fig)
        figs.append(ctx.rel(p))
    notes = [f"Classifier: {model} on the standardized embedding, fitted on the training split ({len(tr)} samples); "
             f"labels from obs[{col!r}]; validation and test are held out."]
    if excluded:
        notes.append(f"Classes with fewer than {exclude_classes_below} training samples were excluded from fitting "
                     f"and evaluation: {excluded}.")
    out = {"labels": Artifact("labels", pred, {"kind": "predicted", "method": f"{model} classifier", "label": col}),
           "table": Artifact("table", tab, {"description": "per-class F1 (validation, test) and support"})}
    return ToolResult(outputs=out, metrics={k: (v if isinstance(v, int) else round(float(v), 4)) for k, v in m.items()}, figures=figs,
                      tables={"per_class_f1": tab.to_dict("records")}, notes=notes)


@tool("classify_compare")
def classify_compare(ctx: ToolContext, inputs: dict, model: str = "logreg", label: str | None = None,
                     exclude_classes_below: int = 5, **_) -> ToolResult:
    per = {}
    for name, E in inputs["candidates"].items():
        Z, y, col, classes, rows, _, _ = _prepare(ctx, E, label, int(exclude_classes_below))
        if not len(rows["val"]):
            raise ToolError("classify_compare needs a non-empty validation split")
        clf = make_model(model, ctx.seed, len(rows["train"])).fit(Z[rows["train"]], y[rows["train"]])
        s = _scores(y[rows["val"]], clf.predict(Z[rows["val"]]).astype(str), "val")
        per[name] = {k: round(v, 4) for k, v in s.items()}
    return ToolResult(metrics={"per_candidate": per,
                               "higher_is_better": {"val_macro_f1": True, "val_balanced_accuracy": True,
                                                    "val_accuracy": True}},
                      notes=[f"Feature-set comparison: the same {model} classifier and seed for every candidate, "
                             "fitted on train, scored on validation."])


def _syn_embedding(ds):
    return Artifact("embedding", np.asarray(ds.modalities["m1"].X, np.float32), {"modality": "m1", "method": "raw m1"})


SMOKE = {
    "classify": {"data": "synthetic", "build": lambda ds, ctx: ({"embedding": _syn_embedding(ds)}, {})},
    "classify_compare": {"data": "synthetic", "build": lambda ds, ctx: (
        {"candidates": {"m1": _syn_embedding(ds),
                        "m2": Artifact("embedding", np.asarray(ds.modalities["m2"].X, np.float32), {"modality": "m2"})}},
        {})},
}
