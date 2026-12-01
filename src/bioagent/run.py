"""Run directory: the only state of an analysis. Every command reads and writes files here, so a run
can be inspected, resumed and replayed.

Layout::

    run.json            arguments of `init`
    dataset.pkl         loaded dataset snapshot (replay does not need the original files)
    profile.json        data profile, dataset facts, detected challenges
    plan.json           validated locked plan (+ revision history)
    inputs/             the agent's draft files (plan, revision, narrative)
    steps/<id>.json     one record per executed step (status, params, metrics, figures, notes)
    artifacts/          step outputs (<step>.<output>.pkl)
    comparisons.json    selection results
    criteria.json       pre-registered criteria outcomes
    decisions.json      decision log (each decision cites evidence keys that must resolve)
    commands.json       every toolkit command, for replay
    custom/             glue code written by the agent, with its outputs
    figures/            all figures
    report.md/.html/.pdf
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .utils import read_json, write_json


class Run:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not (self.path / "run.json").exists():
            raise FileNotFoundError(f"{self.path} is not a run directory (no run.json); run `init` first")

    # -- files -----------------------------------------------------------------
    def json(self, name: str, default: Any = None) -> Any:
        p = self.path / name
        return read_json(p) if p.exists() else default

    def write(self, name: str, obj: Any) -> None:
        p = self.path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json(p, obj)

    @property
    def info(self) -> dict:
        return self.json("run.json")

    def dataset(self):
        from .data import Dataset

        return Dataset.load(self.path / "dataset.pkl")

    def step_record(self, step_id: str) -> dict | None:
        return self.json(f"steps/{step_id}.json")

    def artifact_path(self, step_id: str, output: str) -> Path:
        return self.path / "artifacts" / f"{step_id}.{output}.pkl"

    # -- logs ------------------------------------------------------------------
    def log_command(self, cmd: str, args: dict) -> None:
        cmds = self.json("commands.json", [])
        cmds.append({"cmd": cmd, "args": args, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.write("commands.json", cmds)

    def log_decision(self, step: str, decision: str, rationale: str, evidence: list[str] | None = None) -> dict:
        """Append a decision. Every evidence key must resolve to a value computed in this run."""
        from .keys import resolve

        ev = {}
        for k in evidence or []:
            ev[k] = resolve(self, k)          # raises KeyError for a key the run never computed
        d = {"step": step, "decision": decision, "rationale": rationale, "evidence": ev,
             "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        log = self.json("decisions.json", [])
        log.append(d)
        self.write("decisions.json", log)
        return d


def new_run_dir(home: Path, dataset: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(dataset).stem)[:40]
    p = Path(home) / "runs" / f"{name}_{stamp}"
    p.mkdir(parents=True, exist_ok=False)
    return p
