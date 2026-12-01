"""One-command headless run of the agent: `python -m uv run python -m bioagent.launch --data <d>
--objective "<text>" [--export <name>]`.

Launches Claude Code non-interactively (`claude -p`) with this repository as a plugin and the
`/bioagent:run` skill, the model pinned, questions disabled and only the toolkit and file tools
allowed (adapted from the dr-agent's preflight launcher). The working directory is outside the
repository so the build instructions in the repo do not reach the agent. The stream-json
transcript and a summary (cost, turns, duration, run directory) are saved next to the runs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODEL = "claude-opus-5-5"     # pinned so a run does not depend on the user's default model
ALLOWED = ["Bash(bioagent:*)", "Bash(ls:*)", "Bash(cat:*)", "Bash(mkdir:*)", "Read", "Write", "Edit", "Glob",
           "Grep", "Skill"]


def build_command(claude: str, prompt: str) -> list[str]:
    return [claude, "-p", prompt, "--model", MODEL, "--plugin-dir", REPO.as_posix(),
            "--settings", json.dumps({"disableAllHooks": True}), "--strict-mcp-config",
            "--disallowedTools", "PowerShell", "--allowedTools", *ALLOWED,
            "--output-format", "stream-json", "--verbose"]


def main(argv=None) -> int:
    from .pipeline import home_dir

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--objective", required=True)
    ap.add_argument("--export", default=None, help="e.g. generated_report_1 (copied to <repo>/outputs/<name>/)")
    ap.add_argument("--budget", type=float, default=25.0)
    ap.add_argument("--label", default=None)
    ap.add_argument("--home", default=None)
    args = ap.parse_args(argv)

    claude = shutil.which("claude")
    if claude is None:
        raise SystemExit("claude (Claude Code CLI) is not on PATH")
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    if shutil.which("bioagent", path=env["PATH"]) is None:
        raise SystemExit("the bioagent toolkit is not installed in this Python; run `python -m uv sync` in the repo")
    home = home_dir(args.home)
    work = home / "launches" / f"{Path(args.data).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    work.mkdir(parents=True)
    flags = f"--home {json.dumps(str(home))} --budget {args.budget} --no-questions"
    if args.label:
        flags += f" --label {args.label}"
    if args.export:
        flags += f" --export {args.export} --export-root {json.dumps(str(REPO / 'outputs'))}"
    prompt = f"/bioagent:run {args.data} {json.dumps(args.objective)} {flags}"
    t0 = time.time()
    with open(work / "transcript.jsonl", "w", encoding="utf-8") as fh:
        proc = subprocess.run(build_command(claude, prompt), cwd=work, env=env, stdout=fh,
                              stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    result = {}
    for line in (work / "transcript.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            result = ev
    summary = {"prompt": prompt, "exit_code": proc.returncode, "minutes": round((time.time() - t0) / 60, 1),
               "cost_usd": result.get("total_cost_usd"), "turns": result.get("num_turns"),
               "final_message": (result.get("result") or "")[-2000:], "transcript": str(work / "transcript.jsonl"),
               "stderr_tail": (proc.stderr or "")[-1500:]}
    (work / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
