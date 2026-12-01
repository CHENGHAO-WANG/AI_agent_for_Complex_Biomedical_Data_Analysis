"""Capability records: what each registered tool serves, accepts, requires and costs.

Records live in `bioagent/registry/*.yaml` (one file per tool family). Each record:

```yaml
- id: leiden                      # same id as the @tool function
  module: bioagent.tools.singlecell
  stage: cluster                  # see STAGES
  heritage: new                   # dr | gen | mmrl | new  (which earlier agent the method comes from)
  goals: {structure_discovery: primary, differential_characterization: supporting}
  tasks: [clustering]             # task ids from GOALS
  inputs:                         # slot -> accepted artifact types
    graph: {types: [graph]}
    # optional: true   -> slot may be omitted
    # variadic: true   -> slot receives a dict name -> artifact (evaluators comparing candidates)
  outputs: {labels: labels}       # output name -> artifact type
  params:
    resolution: {default: 1.0, type: float, doc: "Leiden resolution"}
  requires: []                    # predicates on the dataset, see FACTS
  addresses: []                   # challenge ids this tool is a remedy for
  uses_labels: false              # reads reference labels (only allowed for prediction / label-transfer tasks)
  transductive: true              # fits on all samples (otherwise on the training split only)
  gpu: false
  timeout_s: 300
  baseline: false                 # a simple reference method other candidates must beat
  evaluates: [n_clusters]         # metric names the tool reports
  description: "..."
```

Smoke-test status (`verified` / `experimental` / `failed`) is kept separately in
`registry/smoke_status.json`, written by `bioagent smoke`.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import yaml

REG_DIR = Path(__file__).parent / "registry"
SMOKE_FILE = REG_DIR / "smoke_status.json"

GOALS: dict[str, dict] = {
    "structure_discovery": {
        "definition": "Find unsupervised organization (populations, gradients, themes) without using labels.",
        "tasks": ["clustering", "representation_benchmark", "topic_discovery"]},
    "integration": {
        "definition": "Build one joint representation of samples from paired modalities or batches.",
        "tasks": ["modality_fusion", "batch_harmonization"]},
    "cross_modal_relation": {
        "definition": "Quantify links between modalities at the feature level or the pair level.",
        "tasks": ["feature_association", "instance_retrieval"]},
    "prediction_annotation": {
        "definition": "Assign known labels to samples (learned with held-out evaluation, or from prior knowledge).",
        "tasks": ["classification", "label_transfer", "marker_annotation"]},
    "differential_characterization": {
        "definition": "Explain what distinguishes groups (given or discovered): markers, enriched terms.",
        "tasks": ["group_markers", "topic_prevalence"]},
    "atypicality": {
        "definition": "Rank unusual samples or discordant modality pairs, and characterize them.",
        "tasks": ["unusual_content", "pair_discordance"]},
    "controlled_synthesis": {
        "definition": "Generate samples for a stated purpose and test fidelity / downstream utility (optional).",
        "tasks": ["augmentation_utility", "synthesis_fidelity"]},
}

LABEL_TASKS = {"classification", "label_transfer"}   # the only tasks whose selection may use labels

STAGES = ("qc", "preprocess", "represent", "integrate", "align", "cluster", "visualize", "annotate", "test",
          "predict", "score", "generate", "evaluate", "describe")

HERITAGE = ("dr", "gen", "mmrl", "new")

# Predicates a record may require; values computed by `facts()`.
FACTS = {
    "paired": "at least two modalities measured on the same samples",
    "labels": "a reference label column is available",
    "batch": "a batch/donor column with more than one level",
    "groups": "a foreground/background group column",
    "intervals": "a count modality carries genomic intervals (gene and peak coordinates)",
    "gpu": "a CUDA GPU is available",
    "kind:<k>": "some modality has kind <k> (rna_counts, atac_counts, numeric, image, text)",
    "kinds:<a>+<b>": "modalities of both kinds are present",
}


def load_records() -> dict[str, dict]:
    recs: dict[str, dict] = {}
    for f in sorted(REG_DIR.glob("*.yaml")):
        for r in yaml.safe_load(f.read_text(encoding="utf-8")) or []:
            r.setdefault("file", f.name)
            for k, v in (("inputs", {}), ("outputs", {}), ("params", {}), ("requires", []), ("addresses", []),
                         ("evaluates", []), ("goals", {}), ("tasks", []), ("uses_labels", False),
                         ("transductive", False), ("gpu", False), ("timeout_s", 600), ("baseline", False),
                         ("description", "")):
                r.setdefault(k, v)
            if r["id"] in recs:
                raise ValueError(f"duplicate registry id {r['id']} in {f.name}")
            recs[r["id"]] = r
    return recs


def schema_problems(recs: dict[str, dict]) -> list[str]:
    """Static checks of the records (used by tests and `bioagent registry --check`)."""
    from .core import ARTIFACT_TYPES

    probs = []
    all_tasks = {t for g in GOALS.values() for t in g["tasks"]}
    for i, r in recs.items():
        if r.get("stage") not in STAGES:
            probs.append(f"{i}: stage {r.get('stage')!r} not in {STAGES}")
        if r.get("heritage") not in HERITAGE:
            probs.append(f"{i}: heritage {r.get('heritage')!r} not in {HERITAGE}")
        for g, role in r["goals"].items():
            if g not in GOALS or role not in ("primary", "supporting"):
                probs.append(f"{i}: bad goal entry {g}: {role}")
        for t in r["tasks"]:
            if t not in all_tasks:
                probs.append(f"{i}: unknown task {t}")
        for s, spec in r["inputs"].items():
            for t in spec.get("types", []):
                if t not in ARTIFACT_TYPES:
                    probs.append(f"{i}: input {s} has unknown type {t}")
        for o, t in r["outputs"].items():
            if t not in ARTIFACT_TYPES:
                probs.append(f"{i}: output {o} has unknown type {t}")
        if r["stage"] == "evaluate" and not r["evaluates"]:
            probs.append(f"{i}: evaluators must list the metrics they report")
    return probs


def load_tools(recs: dict[str, dict] | None = None) -> dict:
    """Import every tool module named in the records and return the function table."""
    from .core import TOOLS

    for m in sorted({r["module"] for r in (recs or load_records()).values()}):
        importlib.import_module(m)
    return TOOLS


def smoke_status() -> dict[str, dict]:
    return json.loads(SMOKE_FILE.read_text(encoding="utf-8")) if SMOKE_FILE.exists() else {}


def facts(ds) -> dict[str, Any]:
    """Dataset facts the `requires` predicates are evaluated against."""
    import torch

    kinds = sorted({m.kind for m in ds.modalities.values()})
    batch_col = ds.meta.get("batch_column")
    return {
        "kinds": kinds,
        "paired": len(ds.modalities) >= 2,
        "labels": ds.label is not None,
        "batch": bool(batch_col) and ds.obs[batch_col].nunique() > 1,
        "groups": ds.group is not None,
        "intervals": any(m.feature_meta is not None and "interval" in m.feature_meta.columns
                         for m in ds.modalities.values()),
        "gpu": torch.cuda.is_available(),
        "n_samples": ds.n,
    }


def unmet(rec: dict, f: dict) -> list[str]:
    """Requirements of a record that the dataset does not satisfy."""
    out = []
    for p in rec["requires"]:
        if p.startswith("kind:"):
            ok = p[5:] in f["kinds"]
        elif p.startswith("kinds:"):
            ok = all(k in f["kinds"] for k in p[6:].split("+"))
        else:
            ok = bool(f.get(p))
        if not ok:
            out.append(p)
    return out


def describe(ds=None, goal: str | None = None, include_ineligible: bool = False) -> dict:
    """Registry listing for the agent: one compact entry per tool, with smoke status and, when a
    dataset is given, eligibility (unmet requirements)."""
    recs = load_records()
    smoke = smoke_status()
    f = facts(ds) if ds is not None else None
    tools = []
    for i, r in recs.items():
        if goal and goal not in r["goals"]:
            continue
        e = {"id": i, "stage": r["stage"], "heritage": r["heritage"], "goals": r["goals"], "tasks": r["tasks"],
             "inputs": {s: ("*" if v.get("variadic") else "") + "|".join(v.get("types", [])) +
                        ("?" if v.get("optional") else "") for s, v in r["inputs"].items()},
             "outputs": r["outputs"],
             "params": {k: v.get("default") for k, v in r["params"].items()},
             "smoke": smoke.get(i, {}).get("status", "untested"),
             "description": r["description"]}
        for k in ("addresses", "requires", "evaluates"):
            if r[k]:
                e[k] = r[k]
        for k in ("uses_labels", "transductive", "gpu", "baseline"):
            if r[k]:
                e[k] = True
        if f is not None:
            miss = unmet(r, f)
            if miss:
                if not include_ineligible:
                    continue
                e["unmet"] = miss
        tools.append(e)
    return {"goals": GOALS, "artifact_note": "see bioagent.core for artifact types", "n_tools": len(tools),
            "tools": tools}
