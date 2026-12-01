"""Runs one plan step or one comparison evaluator in its own process.

Invoked as `python -m bioagent._worker <run_dir> step|comparison <id> <timeout_s>` by the runner,
never directly. Success and expected failures both leave a record; anything that kills the process
leaves a `running` record that the parent replaces with a synthesized failure.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def resolve_ref(run, ds, ref: str, plan: dict):
    from .core import Artifact
    from .invoke import data_artifact

    if ref.startswith("data:"):
        return data_artifact(ds, ref[5:])
    if ref.startswith("select:"):
        cid = ref[7:]
        res = run.json("comparisons.json", {}).get(cid)
        if not res or not res.get("selected"):
            raise RuntimeError(f"comparison {cid} has no selection yet")
        return resolve_ref(run, ds, res["candidates"][res["selected"]], plan)
    step, _, out = ref.partition(".")
    rec = run.step_record(step)
    if rec is None or rec.get("status") != "ok":
        raise RuntimeError(f"input {ref}: step {step} has not completed successfully")
    if not out:
        outs = list(rec.get("outputs", {}))
        if not outs:
            raise RuntimeError(f"input {ref}: step {step} produced no outputs")
        out = outs[0]
    p = run.artifact_path(step, out)
    if not p.exists():
        raise RuntimeError(f"input {ref}: artifact {p.name} missing")
    return Artifact.load(p)


def _resolve_inputs(run, ds, spec: dict, plan: dict) -> dict:
    out = {}
    for slot, v in (spec or {}).items():
        if isinstance(v, dict):
            out[slot] = {k: resolve_ref(run, ds, r, plan) for k, r in v.items()}
        else:
            out[slot] = resolve_ref(run, ds, v, plan)
    return out


def _clean(obj):
    """JSON-safe metrics (numpy scalars, NaN)."""
    import math

    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else round(v, 6)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def run_custom(run, step: dict, timeout: float) -> dict:
    """Glue code written by the agent: runs as a script with the run directory in its environment."""
    p = step["params"]
    script = run.path / p["script"] if not Path(p["script"]).is_absolute() else Path(p["script"])
    prev = run.step_record(step["id"]) or {}
    attempts = int(prev.get("attempts", 0)) + 1
    if attempts > 2:
        return {"status": "failed", "error": "custom code already used its 2 attempts", "attempts": attempts - 1}
    if not script.exists():
        return {"status": "failed", "error": f"script {script} not found", "attempts": attempts}
    env = {**os.environ, "BIOAGENT_RUN": str(run.path), "BIOAGENT_STEP": step["id"]}
    t0 = time.time()
    try:
        proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=timeout,
                              env=env, encoding="utf-8", errors="replace", cwd=str(run.path))
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": f"custom script exceeded {timeout:.0f} s", "attempts": attempts}
    from .utils import read_json

    side = run.path / "custom" / f"{step['id']}.result.json"
    res = read_json(side) if side.exists() else {}
    if proc.returncode != 0:
        return {"status": "failed", "attempts": attempts, "seconds": round(time.time() - t0, 1),
                "error": "\n".join(proc.stderr.strip().splitlines()[-15:])}
    return {"status": "ok", "attempts": attempts, "seconds": round(time.time() - t0, 1),
            "outputs": res.get("outputs", {}), "metrics": res.get("metrics", {}),
            "figures": res.get("figures", []), "notes": [f"custom code ({p['purpose']}): {p['script']}"],
            "stdout_tail": "\n".join(proc.stdout.strip().splitlines()[-10:])}


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    run_dir, kind, job_id, timeout = argv[0], argv[1], argv[2], float(argv[3])
    from .core import ToolContext, ToolError
    from .invoke import invoke
    from .run import Run
    from .utils import Deadline, seed_everything

    run = Run(run_dir)
    plan = run.json("plan.json")
    rec_name = f"steps/{job_id}.json" if kind == "step" else f"steps/cmp__{job_id}.json"
    if kind == "step":
        job = next(s for s in plan["steps"] if s["id"] == job_id)
        tool_id, params, in_spec = job["tool"], job.get("params") or {}, job.get("inputs") or {}
    else:
        job = next(c for c in plan["comparisons"] if c["id"] == job_id)
        tool_id, params = job["evaluator"], job.get("evaluator_params") or {}
        from .registry import load_records

        er = load_records()[tool_id]
        slot = next(k for k, v in er["inputs"].items() if v.get("variadic"))
        in_spec = {slot: job["candidates"], **(job.get("evaluator_inputs") or {})}
    base = {"id": job_id, "kind": kind, "tool": tool_id, "params": params, "inputs": in_spec,
            "started": time.strftime("%H:%M:%S")}
    prev = run.json(rec_name) or {}
    if tool_id == "custom":
        base["attempts"] = prev.get("attempts", 0)
    run.write(rec_name, {**base, "status": "running", "pid": os.getpid(), "started_epoch": time.time(),
                         "timeout_s": timeout})
    t0 = time.time()
    seed = int(run.info.get("seed", 0))
    seed_everything(seed)
    try:
        if tool_id == "custom":
            out = run_custom(run, job, timeout)
            run.write(rec_name, {**base, **out})
            return 0
        ds = run.dataset()
        if kind == "comparison":
            # candidates that failed are left out; the runner already knows
            cands = {}
            for n, r in job["candidates"].items():
                try:
                    cands[n] = resolve_ref(run, ds, r, plan)
                except RuntimeError:
                    pass
            inputs = {slot: cands, **_resolve_inputs(run, ds, job.get("evaluator_inputs"), plan)}
        else:
            inputs = _resolve_inputs(run, ds, in_spec, plan)
        ctx = ToolContext(ds=ds, run_path=run.path, step_id=job_id if kind == "step" else f"cmp__{job_id}",
                          seed=seed, deadline=Deadline(max(10.0, timeout - 20)))
        res = invoke(tool_id, ctx, inputs, params)
        (run.path / "artifacts").mkdir(exist_ok=True)
        outs = {}
        for name, a in res.outputs.items():
            a.meta.setdefault("producer", f"{job_id}:{tool_id}")
            a.save(run.artifact_path(job_id, name))
            outs[name] = a.describe()
        run.write(rec_name, {**base, "status": "ok", "seconds": round(time.time() - t0, 1), "outputs": outs,
                             "metrics": _clean(res.metrics), "figures": res.figures, "tables": _clean(res.tables),
                             "notes": res.notes})
        return 0
    except ToolError as e:
        run.write(rec_name, {**base, "status": "failed", "seconds": round(time.time() - t0, 1),
                             "error": f"ToolError: {e}"})
        return 1
    except Exception as e:  # unexpected: keep the traceback for diagnosis
        run.write(rec_name, {**base, "status": "failed", "seconds": round(time.time() - t0, 1),
                             "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]})
        return 2


if __name__ == "__main__":
    sys.exit(main())
