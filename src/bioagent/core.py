"""Tool contract shared by every registered analysis tool.

A *tool* is a Python function written at build time that wraps an established package. The agent
never writes tools; at run time it only chooses tools, wires their inputs and sets parameters in the
plan. Each tool is registered twice: the function here (`@tool("id")`) and a capability record in
`bioagent/registry/*.yaml` (what it serves, accepts, requires and costs). `tests/test_registry.py`
checks that the two agree.

Signature::

    @tool("leiden")
    def leiden(ctx: ToolContext, inputs: dict[str, Artifact], resolution: float = 1.0, **_) -> ToolResult

`inputs` maps the slot names of the capability record to artifacts. Variadic slots (record
`variadic: true`, used by evaluators that compare candidates) receive a dict name -> Artifact.
Parameters arrive as keyword arguments, already merged with the record defaults.

Artifacts are typed; the type decides what a tool may consume (e.g. Leiden never takes a `viz2d`).
Types and their `data` payload:

| type               | data                                              | typical meta keys                   |
|--------------------|---------------------------------------------------|-------------------------------------|
| `counts`           | scipy csr (n x p) raw counts                      | modality, kind, feature_names, feature_meta |
| `matrix`           | ndarray or csr (n x p) processed features          | modality, feature_names, steps      |
| `embedding`        | ndarray (n x d) analytical representation          | modality / modalities, method       |
| `paired_embedding` | {"a": ndarray, "b": ndarray} in one shared space   | modalities: [a_name, b_name]        |
| `graph`            | scipy csr (n x n) symmetric connectivities         | k, method                           |
| `viz2d`            | ndarray (n x 2) for figures only                   | method                              |
| `labels`           | ndarray[str] (n), "" = not assigned / abstained    | kind: cluster|predicted|annotation  |
| `scores`           | ndarray[float] (n), higher = more atypical         | direction                           |
| `table`            | pandas DataFrame                                   | description                         |
| `images`           | list[bytes] (JPEG)                                 | modality                            |
| `texts`            | list[str]                                          | modality                            |
| `model`            | any picklable fitted object                        | method                              |

Rows always follow the dataset's sample order (`ctx.ds.obs`). Tools that learn parameters fit on
`ctx.train_idx` only unless the record says `transductive: true`.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .utils import Deadline

ARTIFACT_TYPES = ("counts", "matrix", "embedding", "paired_embedding", "graph", "viz2d", "labels",
                  "scores", "table", "images", "texts", "model")


@dataclass
class Artifact:
    type: str
    data: Any
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.type not in ARTIFACT_TYPES:
            raise ValueError(f"unknown artifact type {self.type!r}")

    def describe(self) -> dict:
        """Short summary for step records (no payload)."""
        d: dict[str, Any] = {"type": self.type}
        x = self.data
        if self.type == "paired_embedding":
            d["shape"] = [list(x["a"].shape), list(x["b"].shape)]
        elif hasattr(x, "shape"):
            d["shape"] = list(x.shape)
        elif isinstance(x, list):
            d["n"] = len(x)
        for k in ("modality", "modalities", "method", "kind"):
            if k in self.meta:
                d[k] = self.meta[k]
        return d

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> "Artifact":
        with open(path, "rb") as fh:
            return pickle.load(fh)


@dataclass
class ToolResult:
    outputs: dict[str, Artifact] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)    # scalars (or small nested dicts); cited in the report
    figures: list[str] = field(default_factory=list)           # paths relative to the run dir
    tables: dict[str, Any] = field(default_factory=dict)       # small JSON-able tables for the report
    notes: list[str] = field(default_factory=list)             # caveats the report must carry


@dataclass
class ToolContext:
    """What a tool may know about the run besides its inputs."""
    ds: Any                       # bioagent.data.Dataset (obs, split, label, modalities, meta)
    run_path: Path
    step_id: str
    seed: int = 0
    deadline: Deadline = field(default_factory=lambda: Deadline(None))

    @property
    def train_idx(self) -> np.ndarray:
        return self.ds.idx("train")

    @property
    def val_idx(self) -> np.ndarray:
        return self.ds.idx("val")

    @property
    def test_idx(self) -> np.ndarray:
        return self.ds.idx("test")

    def labels(self) -> np.ndarray | None:
        """Reference labels. Tools whose record says `uses_labels: true` may read them; everything
        else must not (labels are audit-only unless the task is prediction/label transfer)."""
        return self.ds.labels()

    def figure(self, name: str) -> Path:
        """Path for a figure of this step: figures/<step_id>__<name>.png."""
        d = self.run_path / "figures"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{self.step_id}__{name}.png"

    def rel(self, p: Path) -> str:
        return Path(p).relative_to(self.run_path).as_posix()


TOOLS: dict[str, Callable] = {}


def tool(tool_id: str):
    """Register a tool function under the id used by its capability record."""
    def deco(fn):
        if tool_id in TOOLS:
            raise ValueError(f"duplicate tool id {tool_id}")
        TOOLS[tool_id] = fn
        fn.tool_id = tool_id
        return fn
    return deco


class ToolError(RuntimeError):
    """Expected failure of a tool (bad input for this method, method not applicable). The message is
    shown to the agent, so say what to change."""
