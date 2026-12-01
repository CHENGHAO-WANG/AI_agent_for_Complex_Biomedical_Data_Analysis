"""Command-line interface of the bioagent toolkit. Every command prints a JSON result on stdout after a
`=== RESULT ===` marker, so the agent can read it reliably even when libraries print progress."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import traceback
import warnings

MARKER = "=== RESULT ==="


def _quiet():
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for name in ("anndata", "numba", "huggingface_hub", "transformers", "open_clip", "scvi", "lightning"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _emit(obj) -> None:
    from .utils import _default

    print(MARKER)
    print(json.dumps(obj, indent=2, default=_default))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bioagent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("registry", help="list registered tools (eligible for a run's dataset if --run is given)")
    s.add_argument("--run", default=None)
    s.add_argument("--goal", default=None)
    s.add_argument("--all", action="store_true", help="include tools the dataset cannot support (with reasons)")
    s.add_argument("--check", action="store_true", help="check records against the tool functions")

    s = sub.add_parser("init", help="load + profile a dataset, detect challenges, create a run directory")
    s.add_argument("--data", required=True, help="built-in (pbmc_multiome | roco | synthetic), a file "
                   "(.h5mu .h5ad .h5 .npz .csv .tsv .parquet), a folder of .h5ad files or of images")
    s.add_argument("--objective", default=None)
    s.add_argument("--label", default=None, help="reference label column; 'none' to ignore labels")
    s.add_argument("--budget", type=float, default=25.0, help="time budget in minutes for execution")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--home", default=None, help="results root (runs/, outputs/); default $BIOAGENT_HOME or "
                   "D:\\PythonProject\\bio-agent-runs")
    s.add_argument("--no-questions", action="store_true")
    s.add_argument("--run-dir", default=None)

    s = sub.add_parser("plan", help="validate and lock the analysis plan")
    s.add_argument("--run", required=True)
    s.add_argument("--file", required=True)
    s.add_argument("--allow-untested", action="store_true", help="development only: accept tools without a "
                   "passed smoke test")

    s = sub.add_parser("execute", help="run all pending steps, comparisons and criteria checks")
    s.add_argument("--run", required=True)
    s.add_argument("--only", default=None, help="comma-separated step ids")

    s = sub.add_parser("revise", help="one revision round (replace/add steps, comparisons, criteria)")
    s.add_argument("--run", required=True)
    s.add_argument("--file", required=True)

    s = sub.add_parser("show", help="show a step record, a comparison, the criteria or the profile")
    s.add_argument("--run", required=True)
    s.add_argument("what", help="step id | cmp:<id> | criteria | profile | challenges | decisions")

    s = sub.add_parser("note", help="append a decision to the decision log")
    s.add_argument("--run", required=True)
    s.add_argument("--step", required=True)
    s.add_argument("--decision", required=True)
    s.add_argument("--rationale", default="")
    s.add_argument("--evidence", default="", help="comma-separated evidence keys (must resolve)")

    s = sub.add_parser("status", help="which steps/comparisons are done")
    s.add_argument("--run", required=True)

    s = sub.add_parser("report", help="render report.md/html/pdf + methods summary; optionally export")
    s.add_argument("--run", required=True)
    s.add_argument("--narrative", default=None, help="JSON with the agent's interpretive sections")
    s.add_argument("--export", default=None, help="name for <repo>/outputs/<name>/ (e.g. generated_report_1)")
    s.add_argument("--export-root", default=None, help="folder that receives the export (default: <home>/outputs)")

    s = sub.add_parser("replay", help="re-execute a finished run from its logged files, without the agent")
    s.add_argument("src")
    s.add_argument("--dst", default=None)
    s.add_argument("--export", default=None)

    s = sub.add_parser("smoke", help="smoke-test registered tools on small subsamples (<= 2 min each)")
    s.add_argument("--tools", default=None, help="comma-separated tool ids (default: all)")
    s.add_argument("--timeout", type=float, default=120.0)
    return p


def main(argv=None) -> int:
    _quiet()
    args = build_parser().parse_args(argv)
    from . import pipeline as P
    from .plan import PlanError
    from .run import Run

    try:
        if args.cmd == "registry":
            from .registry import describe, load_records, load_tools, schema_problems

            if args.check:
                recs = load_records()
                tools = load_tools(recs)
                res = {"schema_problems": schema_problems(recs),
                       "records_without_function": sorted(set(recs) - set(tools)),
                       "functions_without_record": sorted(set(tools) - set(recs)), "n_records": len(recs)}
            else:
                ds = Run(args.run).dataset() if args.run else None
                res = describe(ds, args.goal, args.all)
        elif args.cmd == "init":
            res = P.init_run(args.data, args.objective, args.label, args.budget, args.seed, args.no_questions,
                             home=args.home, run_dir=args.run_dir)
        elif args.cmd == "plan":
            res = P.set_plan(Run(args.run), args.file, strict_smoke=not args.allow_untested)
        elif args.cmd == "execute":
            from .runner import execute

            run = Run(args.run)
            only = args.only.split(",") if args.only else None
            run.log_command("execute", {"only": only})
            res = execute(run, only)
        elif args.cmd == "revise":
            res = P.revise(Run(args.run), args.file)
        elif args.cmd == "show":
            run = Run(args.run)
            w = args.what
            if w.startswith("cmp:"):
                res = run.json("comparisons.json", {}).get(w[4:], {"error": f"no comparison {w[4:]} yet"})
            elif w in ("criteria", "profile", "decisions"):
                res = run.json(f"{w}.json", {})
            elif w == "challenges":
                res = run.json("profile.json", {}).get("challenges", [])
            else:
                res = run.step_record(w) or {"error": f"no record for step {w}"}
        elif args.cmd == "note":
            run = Run(args.run)
            ev = [k.strip() for k in args.evidence.split(",") if k.strip()]
            res = run.log_decision(args.step, args.decision, args.rationale, ev)
            run.log_command("note", {"step": args.step, "decision": args.decision, "rationale": args.rationale,
                                     "evidence": ev})
        elif args.cmd == "status":
            res = P.status(Run(args.run))
        elif args.cmd == "report":
            from . import report as R

            run = Run(args.run)
            path = R.render(run, args.narrative)
            run.log_command("report", {"narrative_file": "inputs/narrative.json"})
            res = {"report_md": str(path), "report_html": str(path.with_suffix(".html")),
                   "report_pdf": str(path.with_suffix(".pdf"))}
            if args.export:
                res["exported_to"] = str(R.export(run, args.export, args.export_root))
        elif args.cmd == "replay":
            res = P.replay(args.src, args.dst, args.export)
        elif args.cmd == "smoke":
            from .smoke import run_smoke

            res = run_smoke(args.tools.split(",") if args.tools else None, args.timeout)
        else:
            raise SystemExit(f"unknown command {args.cmd}")
    except (PlanError, ValueError, FileNotFoundError, KeyError) as e:
        _emit({"error": str(e), "type": type(e).__name__})
        return 2
    except Exception as e:  # unexpected: show traceback for diagnosis
        _emit({"error": repr(e), "traceback": traceback.format_exc()[-3000:]})
        return 1
    _emit(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
