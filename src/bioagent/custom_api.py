"""API for glue scripts the agent writes (plan steps with `tool: "custom"`).

Glue code may only adapt, transform, summarize or plot (purposes `adapter`, `transform`, `summary`,
`figure`); it must never implement an analysis method (no clustering, models or statistical tests of
its own: those must be registered tools). A script runs with the run directory as its working
directory and uses this module::

    from bioagent.custom_api import inputs, emit, metric, figure
    arts = inputs()                      # artifacts named in step.params.inputs
    ...
    emit(Artifact("embedding", Z, {...}))  # at most one output, of step.params.output_type
    metric("n_kept", 812)                # cited in the report as <step_id>.n_kept
    fig = figure("overview")             # path to save a matplotlib figure

All results are collected when the script exits (`custom/<step>.result.json`).
"""

from __future__ import annotations

import atexit
import os
from pathlib import Path

from .core import Artifact
from .run import Run
from .utils import write_json

_RUN = Run(os.environ["BIOAGENT_RUN"]) if os.environ.get("BIOAGENT_RUN") else None
_STEP = os.environ.get("BIOAGENT_STEP", "custom")
_RESULT: dict = {"outputs": {}, "metrics": {}, "figures": []}


def _flush():
    if _RUN is not None:
        (_RUN.path / "custom").mkdir(exist_ok=True)
        write_json(_RUN.path / "custom" / f"{_STEP}.result.json", _RESULT)


atexit.register(_flush)


def _step() -> dict:
    return next(s for s in _RUN.json("plan.json")["steps"] if s["id"] == _STEP)


def inputs() -> dict:
    from ._worker import resolve_ref

    plan = _RUN.json("plan.json")
    ds = _RUN.dataset()
    spec = (_step().get("params") or {}).get("inputs", {})
    return {k: resolve_ref(_RUN, ds, r, plan) for k, r in spec.items()}


def dataset():
    return _RUN.dataset()


def emit(a: Artifact, name: str = "output") -> None:
    want = (_step().get("params") or {}).get("output_type")
    if a.type != want:
        raise TypeError(f"emitted {a.type}, the plan declared output_type {want}")
    (_RUN.path / "artifacts").mkdir(exist_ok=True)
    a.meta.setdefault("producer", f"{_STEP}:custom")
    a.save(_RUN.artifact_path(_STEP, name))
    _RESULT["outputs"][name] = a.describe()


def metric(name: str, value) -> None:
    _RESULT["metrics"][name] = value


def figure(name: str) -> Path:
    d = _RUN.path / "figures"
    d.mkdir(exist_ok=True)
    p = d / f"{_STEP}__{name}.png"
    _RESULT["figures"].append(p.relative_to(_RUN.path).as_posix())
    return p
