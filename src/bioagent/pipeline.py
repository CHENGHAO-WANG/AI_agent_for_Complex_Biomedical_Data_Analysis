"""Run-level commands: init, plan, revise, note, status, replay. Execution lives in runner.py,
reports in report.py."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from .plan import PlanError, validate
from .run import Run, new_run_dir
from .utils import read_json

DEFAULT_HOME = Path(r"D:\PythonProject\bio-agent-runs")


def home_dir(home: str | None) -> Path:
    if home:
        return Path(home)
    if os.environ.get("BIOAGENT_HOME"):
        return Path(os.environ["BIOAGENT_HOME"])
    return DEFAULT_HOME if DEFAULT_HOME.parent.exists() else Path.cwd()


def init_run(data: str, objective: str | None, label: str | None, budget: float, seed: int, no_questions: bool,
             home: str | None = None, run_dir: str | None = None, dataset=None) -> dict:
    from .data import load_dataset
    from .profile import build_profile
    from .registry import describe

    h = home_dir(home)
    ds = dataset if dataset is not None else load_dataset(data, seed=seed, home=str(h), label=label)
    p = Path(run_dir) if run_dir else new_run_dir(h, ds.name if data in ("pbmc_multiome", "roco", "synthetic")
                                                   else data)
    p.mkdir(parents=True, exist_ok=True)
    ds.save(p / "dataset.pkl")
    info = {"data": data, "dataset": ds.name, "objective_text": objective or "", "label": label,
            "budget_minutes": budget, "seed": seed, "no_questions": no_questions, "home": str(h),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "run_dir": str(p)}
    from .utils import write_json

    write_json(p / "run.json", info)
    run = Run(p)
    prof = build_profile(ds, seed)
    run.write("profile.json", prof)
    run.log_command("init", {**{k: info[k] for k in ("data", "objective_text", "label", "budget_minutes", "seed",
                                                      "no_questions")}})
    reg = describe(ds)
    return {"run_dir": str(p), "objective": objective or "", "budget_minutes": budget,
            "no_questions": no_questions, "profile": {k: v for k, v in prof.items() if k != "challenges"},
            "challenges": prof["challenges"],
            "eligible_tools": len(reg["tools"]),
            "next": "read the challenges, run `registry --run <run_dir>` for the eligible tools, then write the plan"}


def set_plan(run: Run, file: str, strict_smoke: bool = True) -> dict:
    plan = read_json(Path(file))
    if run.json("plan.json") is not None and (run.path / "steps").exists() and any((run.path / "steps").iterdir()):
        raise PlanError("the plan is locked: steps have already run. Use `revise` (one round allowed)")
    ds = run.dataset()
    warns = validate(plan, ds, run.json("profile.json"), strict_smoke=strict_smoke)
    plan["locked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    plan.setdefault("budget_minutes", run.info["budget_minutes"])
    (run.path / "inputs").mkdir(exist_ok=True)
    shutil.copy(file, run.path / "inputs" / "plan.json") if Path(file).resolve() != (
        run.path / "inputs" / "plan.json").resolve() else None
    run.write("plan.json", plan)
    run.log_command("plan", {"plan_file": "inputs/plan.json", "strict_smoke": strict_smoke})
    return {"ok": True, "warnings": warns, "n_steps": len(plan["steps"]),
            "n_comparisons": len(plan.get("comparisons", [])), "n_criteria": len(plan.get("criteria", []))}


def _dependents(plan: dict, roots: set[str]) -> set[str]:
    """Steps and comparisons downstream of `roots` (transitively)."""
    from .runner import step_deps

    cmps = {c["id"]: c for c in plan.get("comparisons", [])}
    hit = set(roots)
    changed = True
    while changed:
        changed = False
        for cid, c in cmps.items():
            refs = list(c["candidates"].values()) + list((c.get("evaluator_inputs") or {}).values())
            if cid not in hit and any(r.split(".")[0] in hit for r in refs if not r.startswith("data:")):
                hit.add(cid)
                changed = True
        for s in plan["steps"]:
            deps = step_deps(s, plan)
            sel = {r[7:] for v in (s.get("inputs") or {}).values() for r in (v.values() if isinstance(v, dict) else [v])
                   if r.startswith("select:")}
            if s["id"] not in hit and (deps & hit or sel & hit):
                hit.add(s["id"])
                changed = True
    return hit


def revise(run: Run, file: str) -> dict:
    """One revision round: replace or add steps/comparisons/criteria. Changed steps and everything
    downstream are invalidated and re-run by the next `execute`."""
    plan = run.json("plan.json")
    if plan.get("revisions"):
        raise PlanError("the single revision round has already been used")
    rev = read_json(Path(file))
    if not rev.get("rationale"):
        raise PlanError("a revision needs a rationale (which criterion or result triggered it)")
    new = json.loads(json.dumps(plan))
    by_id = {s["id"]: i for i, s in enumerate(new["steps"])}
    changed = set()
    for s in rev.get("replace_steps", []):
        if s["id"] not in by_id:
            raise PlanError(f"replace_steps: no step {s['id']}")
        new["steps"][by_id[s["id"]]] = s
        changed.add(s["id"])
    for s in rev.get("add_steps", []):
        new["steps"].append(s)
    cmp_ids = {c["id"]: i for i, c in enumerate(new.get("comparisons", []))}
    for c in rev.get("replace_comparisons", []):
        if c["id"] not in cmp_ids:
            raise PlanError(f"replace_comparisons: no comparison {c['id']}")
        new["comparisons"][cmp_ids[c["id"]]] = c
        changed.add(c["id"])
    new.setdefault("comparisons", []).extend(rev.get("add_comparisons", []))
    new.setdefault("criteria", []).extend(rev.get("add_criteria", []))
    for g in rev.get("add_goals", []):
        new["goals"].append(g)
    validate({k: v for k, v in new.items() if k not in ("revisions", "locked_at")}, run.dataset(),
             run.json("profile.json"))
    hit = _dependents(new, changed)
    cmps_done = run.json("comparisons.json", {})
    for h in hit:
        for f in (run.path / "steps").glob(f"{h}.json"):
            f.unlink()
        for f in (run.path / "steps").glob(f"cmp__{h}.json"):
            f.unlink()
        for f in (run.path / "artifacts").glob(f"{h}.*.pkl"):
            f.unlink()
        cmps_done.pop(h, None)
    run.write("comparisons.json", cmps_done)
    new["revisions"] = [{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rationale": rev["rationale"],
                         "triggered_by": rev.get("triggered_by", []), "changed": sorted(changed),
                         "added_steps": [s["id"] for s in rev.get("add_steps", [])],
                         "invalidated": sorted(hit)}]
    (run.path / "inputs").mkdir(exist_ok=True)
    shutil.copy(file, run.path / "inputs" / "revision.json") if Path(file).resolve() != (
        run.path / "inputs" / "revision.json").resolve() else None
    run.write("plan.json", new)
    run.log_command("revise", {"revision_file": "inputs/revision.json"})
    return {"ok": True, "invalidated": sorted(hit), "next": "run `execute` again"}


def status(run: Run) -> dict:
    plan = run.json("plan.json")
    st = {"run_dir": str(run.path), "planned": plan is not None, "reported": (run.path / "report.md").exists()}
    if plan:
        st["steps"] = {s["id"]: (run.step_record(s["id"]) or {}).get("status", "pending") for s in plan["steps"]}
        st["comparisons"] = {c["id"]: run.json("comparisons.json", {}).get(c["id"], {}).get("selected", "pending")
                             for c in plan.get("comparisons", [])}
        st["criteria"] = run.json("criteria.json", {}).get("summary")
        st["revision_used"] = bool(plan.get("revisions"))
    from .runner import budget_left

    st["budget_left_minutes"] = round(budget_left(run) / 60, 1)
    return st


def replay(src: str, dst: str | None, export: str | None) -> dict:
    """Re-execute a finished run without the agent: same dataset snapshot, plan, revision, narrative."""
    from . import report as R
    from . import runner
    from .data import Dataset

    srcp = Path(src)
    info = read_json(srcp / "run.json")
    dst = dst or str(srcp) + "_replay"
    init_run(info["data"], info["objective_text"], info.get("label"), info["budget_minutes"] * 3, info["seed"],
             info["no_questions"], home=info.get("home"), run_dir=dst, dataset=Dataset.load(srcp / "dataset.pkl"))
    run = Run(dst)
    set_plan(run, str(srcp / "inputs" / "plan.json"), strict_smoke=False)
    runner.execute(run)
    if (srcp / "inputs" / "revision.json").exists():
        revise(run, str(srcp / "inputs" / "revision.json"))
        runner.execute(run)
    for d in read_json(srcp / "decisions.json") if (srcp / "decisions.json").exists() else []:
        try:
            run.log_decision(d["step"], d["decision"], d["rationale"], list(d.get("evidence", {})))
        except KeyError as e:
            run.log_decision(d["step"], d["decision"], d["rationale"] + f" [replay: evidence changed: {e}]", [])
    narrative = srcp / "inputs" / "narrative.json"
    out = {"replayed_from": str(srcp), "run_dir": dst}
    try:
        path = R.render(run, str(narrative) if narrative.exists() else None)
        out["report_md"] = str(path)
    except Exception as e:  # numbers may have moved; the report says so instead of failing silently
        out["report_error"] = str(e)
    if export:
        out["exported_to"] = str(R.export(run, export))
    return out
