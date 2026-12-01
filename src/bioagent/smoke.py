"""Smoke tests: run every registered tool once on a small subsample, each in its own process with a
wall-clock cap (default 2 minutes, including building its upstream inputs). Results go to
`registry/smoke_status.json`; default plans may only use tools whose status is `verified`.

Smoke datasets: `synthetic` (data.make_synthetic), `pbmc` (500 cells of the 10x Multiome PBMC),
`roco` (ROCOv2 with 60 train / 20 val / 20 test pairs). Subsamples are cached in the data cache.
"""

from __future__ import annotations

import importlib
import json
import pickle
import subprocess
import sys
import time
import traceback

import numpy as np

from .registry import SMOKE_FILE, load_records
from .utils import data_cache


def smoke_dataset(name: str):
    from .data import load_dataset, make_synthetic

    if name == "synthetic":
        return make_synthetic(0)
    cache = data_cache() / "smoke"
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{name}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    if name == "pbmc":
        ds = load_dataset("pbmc_multiome")
        idx = np.sort(np.random.default_rng(0).choice(ds.n, 500, replace=False))
    elif name == "roco":
        ds = load_dataset("roco")
        rng = np.random.default_rng(0)
        idx = np.sort(np.concatenate([rng.choice(ds.idx(s), k, replace=False)
                                      for s, k in (("train", 60), ("val", 20), ("test", 20))]))
    else:
        raise ValueError(f"unknown smoke dataset {name}")
    ds = subset(ds, idx)
    with open(f, "wb") as fh:
        pickle.dump(ds, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return ds


def subset(ds, idx: np.ndarray):
    """Row subset of a Dataset (all modalities, obs, split)."""
    import copy

    out = copy.copy(ds)
    out.modalities = {}
    for k, m in ds.modalities.items():
        mm = copy.copy(m)
        mm.X = m.X[idx] if hasattr(m.X, "shape") else [m.X[i] for i in idx]
        out.modalities[k] = mm
    out.obs = ds.obs.iloc[idx].copy()
    out.split = ds.split[idx]
    out.coords = None if ds.coords is None else ds.coords[idx]
    out.meta = {**ds.meta, "subsample": int(len(idx))}
    return out


def smoke_cases() -> dict[str, tuple[str, dict]]:
    """tool id -> (module, case) for every SMOKE entry of every tool module."""
    cases = {}
    for mod in sorted({r["module"] for r in load_records().values()}):
        m = importlib.import_module(mod)
        for tid, case in getattr(m, "SMOKE", {}).items():
            cases[tid] = (mod, case)
    return cases


def run_one(tool_id: str, timeout: float) -> dict:
    """Body of the child process: build inputs, invoke, report."""
    from .invoke import invoke, quick_context

    mod, case = smoke_cases()[tool_id]
    ds = smoke_dataset(case.get("data", "synthetic"))
    ctx = quick_context(ds, step_id=f"smoke_{tool_id}", seconds=timeout * 0.8)
    t0 = time.time()
    inputs, params = case["build"](ds, ctx)
    res = invoke(tool_id, ctx, inputs, params)
    return {"status": "verified", "seconds": round(time.time() - t0, 1), "data": case.get("data", "synthetic"),
            "outputs": {k: v.describe() for k, v in res.outputs.items()},
            "metrics": {k: v for k, v in list(res.metrics.items())[:8] if isinstance(v, (int, float, str))}}


def run_smoke(tools: list[str] | None = None, timeout: float = 120.0) -> dict:
    recs = load_records()
    cases = smoke_cases()
    status = json.loads(SMOKE_FILE.read_text(encoding="utf-8")) if SMOKE_FILE.exists() else {}
    todo = tools or sorted(recs)
    # build the cached smoke datasets once, outside the per-tool time cap
    for d in sorted({cases[t][1].get("data", "synthetic") for t in todo if t in cases}):
        smoke_dataset(d)
    for t in todo:
        if t not in cases:
            status[t] = {"status": "experimental", "error": "no smoke case", "date": time.strftime("%Y-%m-%d")}
            continue
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, "-m", "bioagent.smoke", t, str(timeout)], capture_output=True,
                               text=True, timeout=timeout + 30, encoding="utf-8", errors="replace")
            line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith("SMOKE_RESULT ")), None)
            if line:
                r = json.loads(line[len("SMOKE_RESULT "):])
            else:
                r = {"status": "failed", "error": f"exit {p.returncode}: " + "\n".join(p.stderr.splitlines()[-8:])}
        except subprocess.TimeoutExpired:
            r = {"status": "failed", "error": f"exceeded {timeout:.0f} s"}
        r["wall_seconds"] = round(time.time() - t0, 1)
        r["date"] = time.strftime("%Y-%m-%d")
        status[t] = r
        SMOKE_FILE.write_text(json.dumps(status, indent=2, sort_keys=True), encoding="utf-8")
    summary = {s: sorted(t for t in todo if status.get(t, {}).get("status") == s)
               for s in ("verified", "failed", "experimental")}
    summary["failures"] = {t: status[t].get("error", "")[:300] for t in summary["failed"]}
    return summary


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    tid, to = sys.argv[1], float(sys.argv[2])
    try:
        out = run_one(tid, to)
    except Exception as e:
        out = {"status": "failed", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:]}
    from .utils import _default

    print("SMOKE_RESULT " + json.dumps(out, default=_default))
