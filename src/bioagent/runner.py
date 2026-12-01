"""Executing a validated plan: steps in isolated subprocesses, comparisons, selection, criteria.

Each step (and each comparison's evaluator) runs in its own Python process
(`python -m bioagent._worker <run> <job>`), as in the dr-agent: a crash, an out-of-memory kill or a
hang becomes a failure record the agent can read, a hard wall-clock cap works on Windows, and GPU
memory is returned between tools. Steps already completed are skipped, so `execute` resumes.

Selection rule (pre-registered in the plan): for each metric, a challenger *wins* when it beats the
baseline by more than `margin` in the metric's better direction and *loses* when it is worse by more
than `margin`. A challenger replaces the baseline only if it wins at least `min_wins` metrics
(default: a majority) and wins more than it loses; among such challengers the one with most wins,
then largest mean improvement, is selected. Otherwise the baseline is kept.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .keys import try_resolve
from .run import Run

CUSTOM_TIMEOUT_S = 600
CUSTOM_MAX_ATTEMPTS = 2


# ================================================================ plan graph helpers

def step_deps(step: dict, plan: dict) -> set[str]:
    """Step ids a step depends on (through references, including via comparisons)."""
    cmps = {c["id"]: c for c in plan.get("comparisons", [])}
    out: set[str] = set()

    def add_ref(r: str):
        if r.startswith("data:"):
            return
        if r.startswith("select:"):
            c = cmps.get(r[7:], {})
            for rr in (c.get("candidates") or {}).values():
                add_ref(rr)
            for rr in (c.get("evaluator_inputs") or {}).values():
                add_ref(rr)
            return
        out.add(r.split(".")[0])

    for v in (step.get("inputs") or {}).values():
        for r in (v.values() if isinstance(v, dict) else [v]):
            add_ref(r)
    for r in (step.get("params") or {}).get("inputs", {}).values() if step.get("tool") == "custom" else []:
        add_ref(r)
    return out


def comparison_ready(run: Run, c: dict) -> bool:
    refs = list((c.get("candidates") or {}).values()) + list((c.get("evaluator_inputs") or {}).values())
    for r in refs:
        if r.startswith("data:"):
            continue
        if r.startswith("select:"):
            if r[7:] not in run.json("comparisons.json", {}):
                return False
            continue
        rec = run.step_record(r.split(".")[0])
        if rec is None or rec.get("status") not in ("ok", "failed", "timeout", "skipped"):
            return False
    return True


# ================================================================ subprocess jobs

def _pid_alive(pid: int) -> bool:
    """Whether a process exists (Windows: OpenProcess + exit code; elsewhere: signal 0)."""
    if os.name == "nt":
        import ctypes

        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def wait_for_orphan(run: Run, rec_name: str) -> dict | None:
    """If a previous `execute` call was interrupted while a worker kept running (the worker is a
    separate process and survives its parent on Windows), wait for that worker instead of starting
    the same job twice. Returns the finished record, or None if there is nothing to wait for."""
    rec = run.json(rec_name)
    if not rec or rec.get("status") != "running" or not rec.get("pid") or not _pid_alive(rec["pid"]):
        return None
    deadline = rec.get("started_epoch", time.time()) + rec.get("timeout_s", 600) + 60
    while _pid_alive(rec["pid"]) and time.time() < deadline:
        time.sleep(2)
        rec = run.json(rec_name) or rec
    rec = run.json(rec_name) or rec
    return rec if rec.get("status") != "running" else None

def _run_job(run: Run, job_id: str, kind: str, timeout_s: float) -> dict:
    """Run one step/comparison job in a child process; synthesize a record if it dies."""
    cmd = [sys.executable, "-m", "bioagent._worker", str(run.path), kind, job_id, str(int(timeout_s))]
    t0 = time.time()
    rec_name = f"steps/{job_id}.json" if kind == "step" else f"steps/cmp__{job_id}.json"
    prev = wait_for_orphan(run, rec_name)
    if prev is not None and prev.get("status") == "ok":
        return prev
    env ={**os.environ, "PYTHONWARNINGS": "ignore", "TOKENIZERS_PARALLELISM": "false"}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 60, env=env,
                              encoding="utf-8", errors="replace")
        rec = run.json(rec_name)
        if rec is None or rec.get("status") == "running":
            tail = "\n".join((proc.stderr or "").strip().splitlines()[-12:])
            rec = {"id": job_id, "status": "failed", "error": f"worker exited with code {proc.returncode} "
                   f"without a record (likely out of memory or a native crash)", "stderr_tail": tail,
                   "seconds": round(time.time() - t0, 1)}
            run.write(rec_name, rec)
    except subprocess.TimeoutExpired:
        rec = {"id": job_id, "status": "timeout", "error": f"exceeded {int(timeout_s)} s wall-clock cap",
               "seconds": round(time.time() - t0, 1)}
        run.write(rec_name, rec)
    return rec


# ================================================================ selection

def select_winner(per: dict[str, dict], higher: dict[str, bool], metrics: list[str], baseline: str,
                  margin: float, min_wins: Any = "majority") -> dict:
    metrics = [m for m in metrics if m in higher] or list(higher)
    need = math.ceil(len(metrics) / 2) if min_wins in (None, "majority") else int(min_wins)
    base = per.get(baseline, {})
    table = {}
    winners = []
    for name, vals in per.items():
        if name == baseline:
            continue
        wins = losses = 0
        imp = []
        for m in metrics:
            b, v = base.get(m), vals.get(m)
            if b is None or v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            d = (v - b) if higher[m] else (b - v)
            imp.append(d)
            if d > margin:
                wins += 1
            elif d < -margin:
                losses += 1
        table[name] = {"wins": wins, "losses": losses, "mean_improvement": round(sum(imp) / len(imp), 4) if imp else None}
        if wins >= need and wins > losses:
            winners.append((wins, table[name]["mean_improvement"] or 0, name))
    if winners:
        winners.sort(reverse=True)
        sel = winners[0][2]
        reason = (f"{sel} beat the baseline {baseline} on {table[sel]['wins']} of {len(metrics)} metrics by more than "
                  f"the margin {margin} (losses: {table[sel]['losses']})")
    else:
        sel = baseline
        reason = (f"no challenger beat the baseline {baseline} on at least {need} of {len(metrics)} metrics by more "
                  f"than the margin {margin}; the baseline is kept")
    return {"selected": sel, "reason": reason, "vs_baseline": table, "metrics_used": metrics, "margin": margin,
            "min_wins": need}


def run_comparison(run: Run, c: dict) -> dict:
    cid = c["id"]
    cands = c["candidates"]
    rule = c.get("rule") or {}
    margin = float(rule.get("margin", 0.02))
    failed = {n: r for n, r in cands.items() if not r.startswith(("data:", "select:")) and
              (run.step_record(r.split(".")[0]) or {}).get("status") != "ok"}
    if c["evaluator"] == "step_metrics":
        per = {}
        for n, r in cands.items():
            if n in failed:
                continue
            rec = run.step_record(r.split(".")[0])
            per[n] = {m: rec["metrics"].get(m) for m in c["metrics"]}
        higher = c["higher_is_better"]
        ev_rec = {"status": "ok"}
    else:
        ev_rec = _run_job(run, cid, "comparison", timeout_s=float(c.get("timeout_s", 900)))
        if ev_rec.get("status") != "ok":
            res = {"id": cid, "status": "failed", "error": ev_rec.get("error"), "selected": c["baseline"],
                   "reason": "evaluator failed; the baseline is kept by default", "candidates": cands,
                   "serves": c.get("serves")}
            _store_cmp(run, cid, res)
            return res
        per = ev_rec["metrics"]["per_candidate"]
        higher = ev_rec["metrics"]["higher_is_better"]
    metrics = c.get("metrics") or list(higher)
    if c["baseline"] in failed:
        res = {"id": cid, "status": "failed", "error": f"baseline {c['baseline']} failed",
               "selected": None, "candidates": cands, "serves": c.get("serves"), "per_candidate": per}
        _store_cmp(run, cid, res)
        return res
    sel = select_winner(per, higher, metrics, c["baseline"], margin, rule.get("min_wins"))
    res = {"id": cid, "status": "ok", "serves": c.get("serves"), "evaluator": c["evaluator"], "candidates": cands,
           "baseline": c["baseline"], "per_candidate": per, "higher_is_better": higher,
           "extra": {k: v for k, v in (ev_rec.get("metrics") or {}).items()
                     if k not in ("per_candidate", "higher_is_better")},
           "failed_candidates":
           sorted(failed), "figures": ev_rec.get("figures", []), "notes": ev_rec.get("notes", []), **sel}
    _store_cmp(run, cid, res)
    return res


def _store_cmp(run: Run, cid: str, res: dict) -> None:
    allc = run.json("comparisons.json", {})
    allc[cid] = res
    run.write("comparisons.json", allc)


# ================================================================ criteria

def check_criteria(run: Run, plan: dict) -> dict:
    out = []
    ops = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, "<": lambda a, b: a < b}
    for cr in plan.get("criteria", []):
        ok, val = try_resolve(run, cr["key"])
        t = cr["target"]
        if isinstance(t, dict):
            okt, tv = try_resolve(run, t["key"])
            target = (tv + float(t.get("plus", 0))) if okt and isinstance(tv, (int, float)) else None
        else:
            okt, target = True, float(t)
        r = {"id": cr["id"], "goal": cr.get("goal"), "key": cr["key"], "op": cr["op"],
             "description": cr.get("description", "")}
        if not ok or not okt or target is None or not isinstance(val, (int, float)):
            r.update(status="not_evaluable", value=val if ok else None, target=target,
                     reason=val if not ok else "target unresolved")
        else:
            band = float(cr.get("weak_band", 0.0))
            if ops[cr["op"]](val, target):
                st = "pass"
            elif cr["op"] in (">=", ">") and val >= target - band or cr["op"] in ("<=", "<") and val <= target + band:
                st = "weak"
            else:
                st = "fail"
            r.update(status=st, value=round(float(val), 4), target=round(float(target), 4))
        out.append(r)
    res = {"criteria": out, "summary": {s: sum(1 for r in out if r["status"] == s)
                                        for s in ("pass", "weak", "fail", "not_evaluable")}}
    run.write("criteria.json", res)
    return res


# ================================================================ execution

def budget_left(run: Run) -> float:
    info = run.info
    spent = run.json("budget.json", {}).get("spent_s", 0.0)
    return info["budget_minutes"] * 60 - spent


def _spend(run: Run, seconds: float) -> None:
    b = run.json("budget.json", {"spent_s": 0.0})
    b["spent_s"] = round(b.get("spent_s", 0.0) + seconds, 1)
    run.write("budget.json", b)


def execute(run: Run, only: list[str] | None = None) -> dict:
    from .registry import load_records

    plan = run.json("plan.json")
    if plan is None:
        raise FileNotFoundError("no plan.json: run `plan` first")
    recs = load_records()
    cmps = {c["id"]: c for c in plan.get("comparisons", [])}
    done_cmps = run.json("comparisons.json", {})
    summary = {"ran": [], "skipped": [], "failed": [], "comparisons": {}}

    def settle():
        for cid, c in cmps.items():
            if cid not in run.json("comparisons.json", {}) and comparison_ready(run, c):
                t0 = time.time()
                res = run_comparison(run, c)
                _spend(run, time.time() - t0)
                summary["comparisons"][cid] = {"selected": res.get("selected"), "status": res.get("status")}

    for s in plan["steps"]:
        sid = s["id"]
        if only and sid not in only:
            continue
        settle()
        rec = run.step_record(sid)
        if rec and rec.get("status") == "ok":
            continue
        # dependencies
        bad = [d for d in step_deps(s, plan) if (run.step_record(d) or {}).get("status") != "ok"]
        sel_missing = [r for v in (s.get("inputs") or {}).values()
                       for r in (v.values() if isinstance(v, dict) else [v])
                       if r.startswith("select:") and (run.json("comparisons.json", {}).get(r[7:], {})
                                                         .get("selected") is None)]
        if sel_missing:
            bad.append(f"comparison {sel_missing}")
        if bad and not s.get("inputs_optional_failures"):
            # a failed candidate of a comparison does not block steps that use the comparison's winner
            hard = [d for d in bad if not d.startswith("comparison")]
            if hard or sel_missing:
                run.write(f"steps/{sid}.json", {"id": sid, "tool": s.get("tool"), "status": "skipped",
                                                "error": f"upstream not available: {bad}"})
                summary["skipped"].append(sid)
                continue
        left = budget_left(run)
        if left <= 30:
            run.write(f"steps/{sid}.json", {"id": sid, "tool": s.get("tool"), "status": "skipped",
                                            "error": "time budget exhausted"})
            summary["skipped"].append(sid)
            continue
        if s.get("tool") == "custom":
            tmax = CUSTOM_TIMEOUT_S
        else:
            tmax = float(recs[s["tool"]]["timeout_s"])
        timeout = max(30.0, min(tmax, left))
        t0 = time.time()
        rec = _run_job(run, sid, "step", timeout)
        _spend(run, time.time() - t0)
        (summary["ran"] if rec.get("status") == "ok" else summary["failed"]).append(sid)
    settle()
    crit = check_criteria(run, plan)
    summary["criteria"] = crit["summary"]
    summary["budget_left_minutes"] = round(budget_left(run) / 60, 1)
    summary["failed_details"] = {sid: (run.step_record(sid) or {}).get("error", "")[:400] for sid in summary["failed"]}
    return summary
