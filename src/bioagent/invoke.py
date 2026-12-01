"""Calling one tool with contract checks: input types, parameter names, output types.

Used by the step worker and by tests / smoke tests, so a tool behaves the same everywhere.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from .core import Artifact, ToolContext, ToolError, ToolResult
from .registry import load_records, load_tools
from .utils import Deadline

_RECS: dict | None = None


def records() -> dict:
    global _RECS
    if _RECS is None:
        _RECS = load_records()
    return _RECS


def check_inputs(rec: dict, inputs: dict[str, Any]) -> list[str]:
    """Problems with the wiring of `inputs` (artifacts, or descriptions with a 'type' key)."""
    probs = []

    def typ(a):
        return a.type if isinstance(a, Artifact) else a.get("type")

    for slot, spec in rec["inputs"].items():
        if slot not in inputs:
            if not spec.get("optional"):
                probs.append(f"{rec['id']}: missing input '{slot}'")
            continue
        vals = inputs[slot]
        if spec.get("variadic"):
            if not isinstance(vals, dict) or not vals:
                probs.append(f"{rec['id']}: input '{slot}' takes a mapping name -> artifact")
                continue
            items = list(vals.items())
        else:
            items = [(slot, vals)]
        for name, a in items:
            if typ(a) not in spec.get("types", []):
                probs.append(f"{rec['id']}: input '{slot}' ({name}) is a {typ(a)}, accepts {spec.get('types')}")
    for slot in inputs:
        if slot not in rec["inputs"]:
            probs.append(f"{rec['id']}: unknown input slot '{slot}' (slots: {list(rec['inputs'])})")
    return probs


def merged_params(rec: dict, params: dict | None) -> dict:
    params = dict(params or {})
    unknown = [k for k in params if k not in rec["params"]]
    if unknown:
        raise ToolError(f"{rec['id']}: unknown parameter(s) {unknown}; known: {list(rec['params'])}")
    return {**{k: v.get("default") for k, v in rec["params"].items()}, **params}


def invoke(tool_id: str, ctx: ToolContext, inputs: dict[str, Any], params: dict | None = None) -> ToolResult:
    recs = records()
    if tool_id not in recs:
        raise ToolError(f"unknown tool {tool_id!r}")
    rec = recs[tool_id]
    probs = check_inputs(rec, inputs)
    if probs:
        raise ToolError("; ".join(probs))
    fn = load_tools(recs)[tool_id]
    res = fn(ctx, inputs, **merged_params(rec, params))
    if not isinstance(res, ToolResult):
        raise TypeError(f"{tool_id} returned {type(res).__name__}, expected ToolResult")
    for name, a in res.outputs.items():
        want = rec["outputs"].get(name)
        if want is None:
            raise TypeError(f"{tool_id}: output '{name}' is not declared in its record")
        if a.type != want:
            raise TypeError(f"{tool_id}: output '{name}' is {a.type}, record says {want}")
    return res


def quick_context(ds, step_id: str = "test", seed: int = 0, seconds: float | None = None,
                  run_path: Path | None = None) -> ToolContext:
    """A ToolContext on a temporary run directory (tests, smoke tests)."""
    rp = Path(run_path) if run_path else Path(tempfile.mkdtemp(prefix="bioagent_"))
    return ToolContext(ds=ds, run_path=rp, step_id=step_id, seed=seed, deadline=Deadline(seconds))


def data_artifact(ds, modality: str) -> Artifact:
    """The artifact a plan reference `data:<modality>` resolves to."""
    m = ds.modalities[modality]
    meta = {"modality": modality, "kind": m.kind}
    if m.kind == "image":
        return Artifact("images", m.X, meta)
    if m.kind == "text":
        return Artifact("texts", m.X, meta)
    if m.kind in ("rna_counts", "atac_counts"):
        import scipy.sparse as sp

        meta.update(feature_names=m.feature_names, feature_meta=m.feature_meta)
        return Artifact("counts", sp.csr_matrix(m.X), meta)
    meta["feature_names"] = m.feature_names
    return Artifact("matrix", m.X, meta)
