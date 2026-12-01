"""Final report (Markdown + self-contained HTML + PDF), analysis plan and methods summary.

Factual sections are generated from run files (profile, challenges, plan, step records,
comparisons, criteria, decision log). Interpretive sections come from the agent's `narrative.json`.
Numbers in the narrative must be written as evidence-key tokens `[[<key>]]` (optionally
`[[<key>|pct]]` for percentages); the renderer substitutes the computed value and refuses tokens that
do not resolve, and refuses bare decimal numbers or percentages typed into the narrative, so every
number in the report comes from this run.
"""

from __future__ import annotations

import base64
import re
import shutil
import time
from pathlib import Path

from .keys import try_resolve
from .utils import read_json, write_json

NARRATIVE_KEYS = ("summary", "objective_interpretation", "data_and_challenges", "strategy", "results",
                  "evaluation", "conclusions", "recommendations", "limitations")
TOKEN = re.compile(r"\[\[([^\]|]+)(\|pct)?\]\]")
BARE_NUMBER = re.compile(r"(?<![\w@./-])\d+\.\d+(?![\w])|\d+(\.\d+)?\s?%")


class NarrativeError(ValueError):
    pass


# ================================================================ formatting helpers

def _fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return ", ".join(f"{k}={_fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    return "" if v is None else str(v)


def _table(header: list[str], rows: list[list]) -> str:
    if not rows:
        return "_none_\n"
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(_fmt(c).replace("|", "/").replace("\n", " ") for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _bullets(items) -> str:
    if isinstance(items, str):
        return items
    return "\n".join(f"- {i}" for i in items)


def _fig(run_path: Path, rel: str, caption: str) -> str:
    return f"\n![{caption}]({rel})\n\n*{caption}*\n" if (run_path / rel).exists() else ""


def _small_table(tab) -> str:
    """Render a tool's JSON table (list of row dicts, or dict of column lists) compactly."""
    if isinstance(tab, dict) and tab and all(isinstance(v, list) for v in tab.values()):
        cols = list(tab)
        n = min(len(tab[cols[0]]), 12)
        return _table(cols, [[tab[c][i] for c in cols] for i in range(n)])
    if isinstance(tab, list) and tab and isinstance(tab[0], dict):
        cols = list(tab[0])[:8]
        return _table(cols, [[r.get(c) for c in cols] for r in tab[:12]]) + (
            f"\n_{len(tab) - 12} more rows in the step record._\n" if len(tab) > 12 else "")
    if isinstance(tab, dict):
        return _table(["key", "value"], [[k, v] for k, v in list(tab.items())[:20]])
    return f"{tab}\n"


# ================================================================ narrative

def substitute(run, text: str, where: str, problems: list[str]) -> str:
    def rep(m):
        ok, v = try_resolve(run, m.group(1).strip())
        if not ok:
            problems.append(f"{where}: {v}")
            return m.group(0)
        if m.group(2) and isinstance(v, (int, float)):
            return f"{100 * v:.1f}%"
        return _fmt(v)

    stripped = TOKEN.sub("", text)
    for b in BARE_NUMBER.finditer(stripped):
        problems.append(f"{where}: bare number {b.group(0)!r} - cite it as [[<evidence key>]]")
    return TOKEN.sub(rep, text)


def load_narrative(run, narrative_file: str | None) -> dict:
    if not narrative_file:
        return {}
    nar = read_json(Path(narrative_file))
    missing = [k for k in NARRATIVE_KEYS if not nar.get(k)]
    if missing:
        raise NarrativeError(f"narrative is missing {missing}")
    problems: list[str] = []
    out = {}
    for k, v in nar.items():
        if isinstance(v, str):
            out[k] = substitute(run, v, k, problems)
        elif isinstance(v, list):
            out[k] = [substitute(run, x, f"{k}[{i}]", problems) for i, x in enumerate(v)]
        elif isinstance(v, dict):
            out[k] = {kk: substitute(run, x, f"{k}.{kk}", problems) for kk, x in v.items()}
        else:
            out[k] = v
    if problems:
        raise NarrativeError("narrative rejected:\n- " + "\n- ".join(problems))
    dst = run.path / "inputs" / "narrative.json"
    dst.parent.mkdir(exist_ok=True)
    if Path(narrative_file).resolve() != dst.resolve():
        shutil.copy(narrative_file, dst)
    return out


# ================================================================ sections

def plan_markdown(run) -> str:
    """Human-readable locked plan (also exported as analysis_plan.md)."""
    from .registry import load_records

    plan = run.json("plan.json")
    recs = load_records()
    L = [f"# Analysis plan: {run.info['dataset']}\n",
         f"**Objective:** {plan.get('objective', '')}\n",
         f"**Interpretation:** {plan.get('interpretation', '')}\n",
         f"Locked at {plan.get('locked_at', '?')}; budget {plan.get('budget_minutes')} min.\n",
         "## Goals\n",
         _table(["goal", "task", "role", "question", "hypothesis"],
                [[g["id"], g["task"], g.get("role"), g.get("question"), g.get("hypothesis", "")]
                 for g in plan["goals"]]),
         "## Response to detected challenges\n",
         _table(["challenge", "response", "how"], [[c["id"], c["response"], c["how"]]
                                                  for c in plan.get("challenges", [])])]
    if plan.get("assumptions"):
        L += ["## Assumptions\n", _bullets(plan["assumptions"]) + "\n"]
    if plan.get("not_attempted"):
        L += ["## Not attempted\n", _table(["goal", "reason"], [[n.get("goal"), n.get("reason")]
                                                               for n in plan["not_attempted"]])]
    L += ["## Steps\n", _table(
        ["step", "tool", "heritage", "stage", "inputs", "params", "serves", "rationale"],
        [[s["id"], s["tool"], recs.get(s["tool"], {}).get("heritage", "custom"),
          recs.get(s["tool"], {}).get("stage", "glue"),
          _fmt({k: v for k, v in (s.get("inputs") or {}).items()}), _fmt(s.get("params") or {}),
          ", ".join(s.get("serves", [])), s.get("rationale", "")] for s in plan["steps"]])]
    L += ["## Comparisons (selection rules)\n", _table(
        ["comparison", "serves", "candidates", "baseline", "evaluator", "metrics", "rule", "rationale"],
        [[c["id"], c.get("serves"), _fmt(c["candidates"]), c["baseline"], c["evaluator"],
          ", ".join(c.get("metrics") or []), _fmt(c.get("rule") or {"margin": 0.02}), c.get("rationale", "")]
         for c in plan.get("comparisons", [])])]
    L += ["## Pre-registered criteria\n", _table(
        ["criterion", "goal", "key", "op", "target", "weak band", "description"],
        [[c["id"], c.get("goal"), c["key"], c["op"], _fmt(c["target"]), c.get("weak_band", 0),
          c.get("description", "")] for c in plan.get("criteria", [])])]
    for r in plan.get("revisions", []):
        L += ["## Revision\n", f"{r['time']}: {r['rationale']} (triggered by {', '.join(r['triggered_by']) or '-'}; "
              f"changed {', '.join(r['changed']) or '-'}; added {', '.join(r['added_steps']) or '-'}; "
              f"re-ran {', '.join(r['invalidated']) or '-'}).\n"]
    return "\n".join(L)


def methods_markdown(run) -> str:
    from .registry import load_records

    plan = run.json("plan.json")
    recs = load_records()
    used = {}
    for s in plan["steps"]:
        used.setdefault(s["tool"], []).append(s["id"])
    for c in plan.get("comparisons", []):
        if c["evaluator"] != "step_metrics":
            used.setdefault(c["evaluator"], []).append(f"cmp:{c['id']}")
    her = {"dr": "dimension-reduction agent", "gen": "generative-models agent", "mmrl": "multimodal agent",
           "new": "new (package wrapper)"}
    rows = []
    for t, where in used.items():
        r = recs.get(t, {})
        rows.append([t, her.get(r.get("heritage"), "agent glue code"), r.get("stage", "glue"),
                     ", ".join(f"{g} ({role})" for g, role in r.get("goals", {}).items()),
                     ", ".join(where), r.get("description", "custom glue code (see custom/)")])
    counts = {}
    for row in rows:
        counts[row[1]] = counts.get(row[1], 0) + 1
    return ("# Methods summary\n\n"
            "Every analysis method is a registered tool wrapping an established package; the agent selected "
            "the tools and parameters below. *Heritage* names the earlier course agent the method comes from.\n\n"
            + _table(["tool", "heritage", "stage", "goals served", "used in", "what it does"], rows)
            + "\nTools by heritage: " + ", ".join(f"{k}: {v}" for k, v in counts.items()) + "\n")


def render(run, narrative_file: str | None = None) -> Path:
    p = run.path
    info = run.info
    prof = run.json("profile.json", {})
    plan = run.json("plan.json")
    if plan is None:
        raise FileNotFoundError("no plan.json")
    nar = load_narrative(run, narrative_file)
    cmps = run.json("comparisons.json", {})
    crit = run.json("criteria.json", {})
    decisions = run.json("decisions.json", [])
    recs_steps = {s["id"]: run.step_record(s["id"]) or {"status": "pending"} for s in plan["steps"]}
    from .registry import load_records

    recs = load_records()

    L = [f"# Analysis report: {info['dataset']}\n",
         f"*Generated by the bioagent biomedical data-analysis agent on {time.strftime('%Y-%m-%d %H:%M')}. "
         f"Objective: \"{plan.get('objective') or info.get('objective_text')}\"*\n"]
    if nar:
        L += ["## Summary\n", nar["summary"] + "\n"]
    # -- objective and goals
    L += ["## 1. Objective and analysis goals\n"]
    if nar:
        L += [nar["objective_interpretation"] + "\n"]
    L += [_table(["goal", "task", "role", "question", "hypothesis"],
                 [[g["id"], g["task"], g.get("role"), g.get("question"), g.get("hypothesis", "")]
                  for g in plan["goals"]])]
    if plan.get("not_attempted"):
        L += ["Not attempted:\n", _bullets([f"{n.get('goal')}: {n.get('reason')}" for n in plan["not_attempted"]]),
              "\n"]
    # -- data
    L += ["## 2. Data and analytical challenges\n"]
    if nar:
        L += [nar["data_and_challenges"] + "\n"]
    rows = []
    for name, d in prof.get("modalities", {}).items():
        rows.append([name, d.get("kind"), d.get("n_features", d.get("n_images", d.get("n_texts"))),
                     d.get("fraction_zero", ""), d.get("counts_per_sample_median", d.get("words_median", "")),
                     d.get("lsi_comp1_depth_abs_r", "")])
    L += [f"{prof.get('n_samples')} samples; splits {_fmt(prof.get('split_sizes'))}; "
          f"labels: {prof.get('label_column') or 'none'} ({prof.get('n_classes', 0)} classes, audit-only unless "
          f"a prediction task); source: {prof.get('meta', {}).get('source', '')}.\n",
          _table(["modality", "kind", "features", "fraction zero", "median depth / words", "|r| LSI-1 vs depth"],
                 rows)]
    resp = {c["id"]: c for c in plan.get("challenges", [])}
    L += ["\n**Challenges detected by the profiler** (deterministic detectors; each cites the numbers that "
          "triggered it) **and the plan's response:**\n",
          _table(["challenge", "severity", "evidence", "implication", "plan response"],
                 [[c["id"], c["severity"],
                   "; ".join(f"{e['key'].replace('profile.', '')}={_fmt(e['value'])} (threshold {e['threshold']})"
                             for e in c["evidence"]),
                   c["implication"], f"{resp[c['id']]['response']}: {resp[c['id']]['how']}" if c["id"] in resp
                   else "(info)"] for c in prof.get("challenges", [])])]
    # -- strategy
    L += ["## 3. Analysis strategy\n"]
    if nar:
        L += [nar["strategy"] + "\n"]
    L += ["The full locked plan (steps, wiring, parameters, selection rules, criteria) is in "
          "`analysis_plan.md`; the methods used are summarized in `methods_summary.md` and in section 7.\n",
          _table(["step", "tool", "heritage", "serves", "status", "seconds", "rationale"],
                 [[s["id"], s["tool"], recs.get(s["tool"], {}).get("heritage", "glue"), ", ".join(s.get("serves", [])),
                   recs_steps[s["id"]].get("status"), recs_steps[s["id"]].get("seconds", ""), s.get("rationale", "")]
                  for s in plan["steps"]])]
    failed = [(sid, r.get("error", "")) for sid, r in recs_steps.items() if r.get("status") not in ("ok", "pending")]
    if failed:
        L += ["\n**Steps that did not complete:**\n", _bullets([f"`{s}`: {e[:300]}" for s, e in failed]), "\n"]
    for r in plan.get("revisions", []):
        L += [f"\n**Revision round** ({r['time']}): {r['rationale']}. Changed: {', '.join(r['changed']) or '-'}; "
              f"added: {', '.join(r['added_steps']) or '-'}.\n"]
    # -- selection
    L += ["## 4. Method selection (comparisons against baselines)\n",
          "Each comparison was declared before execution with its candidates, baseline, metrics and margin; "
          "a challenger replaces the baseline only if it wins a majority of the metrics by more than the margin.\n"]
    for cid, c in cmps.items():
        L += [f"\n### {cid} ({c.get('serves')})\n"]
        if c.get("status") != "ok":
            L += [f"Comparison failed: {c.get('error')}. Selected: {c.get('selected')}.\n"]
            continue
        mets = c.get("metrics_used") or list(c.get("higher_is_better", {}))
        L += [_table(["candidate"] + [f"{m} ({'↑' if c['higher_is_better'].get(m) else '↓'})" for m in mets]
                     + ["vs baseline"],
                     [[n + (" (baseline)" if n == c["baseline"] else "") + (" **selected**" if n == c["selected"] else "")]
                      + [c["per_candidate"][n].get(m) for m in mets]
                      + [_fmt(c.get("vs_baseline", {}).get(n, "-"))] for n in c["per_candidate"]]),
              f"\n*Decision:* {c.get('reason')}\n"]
        for f in c.get("figures", []):
            L += [_fig(p, f, f"Comparison {cid}")]
    # -- results by goal
    L += ["## 5. Results by goal\n"]
    for g in plan["goals"]:
        key = f"{g['id']}/{g['task']}"
        L += [f"\n### {g['id']} — {g['task']} ({g.get('role')})\n", f"*{g.get('question')}*\n"]
        if nar and isinstance(nar.get("results"), dict) and nar["results"].get(g["id"]):
            L += [nar["results"][g["id"]] + "\n"]
        for s in plan["steps"]:
            if key not in s.get("serves", []):
                continue
            r = recs_steps[s["id"]]
            if r.get("status") != "ok":
                continue
            m = {k: v for k, v in (r.get("metrics") or {}).items() if not isinstance(v, (dict, list))}
            if m:
                L += [f"\n**{s['id']}** (`{s['tool']}`): " + "; ".join(f"{k} = {_fmt(v)}" for k, v in list(m.items())[:10])
                      + "\n"]
            for tname, tab in (r.get("tables") or {}).items():
                L += [f"\n*{s['id']} — {tname}*\n", _small_table(tab)]
            for f in r.get("figures", []):
                L += [_fig(p, f, f"{s['id']} ({s['tool']})")]
            for n in r.get("notes", []):
                L += [f"\n> Note ({s['id']}): {n}\n"]
    # -- evaluation
    L += ["## 6. Evaluation against pre-registered criteria\n"]
    if nar:
        L += [nar["evaluation"] + "\n"]
    L += [_table(["criterion", "goal", "metric key", "value", "op", "target", "status", "description"],
                 [[c["id"], c.get("goal"), c["key"], c.get("value"), c["op"], c.get("target"), c["status"],
                   c.get("description", "")] for c in crit.get("criteria", [])]),
          f"\nSummary: {_fmt(crit.get('summary', {}))}.\n"]
    # -- methods
    L += ["## 7. Methods\n", methods_markdown(run).split("\n", 2)[2]]
    # -- decisions
    if decisions:
        L += ["## 8. Decision log\n",
              _table(["step", "decision", "rationale", "evidence"],
                     [[d["step"], d["decision"], d["rationale"], _fmt(d.get("evidence"))] for d in decisions])]
    # -- conclusions
    if nar:
        L += ["## 9. Conclusions\n", _bullets(nar["conclusions"]) + "\n",
              "## 10. Recommendations\n", _bullets(nar["recommendations"]) + "\n",
              "## 11. Limitations\n", _bullets(nar["limitations"]) + "\n"]
    dev = sorted({c for s in plan["steps"] for c in recs.get(s["tool"], {}).get("caveats", [])})
    if dev:
        L += ["\n**Tool development caveats** (recorded in the tool registry):\n", _bullets(dev) + "\n"]
    notes = sorted({n for r in recs_steps.values() for n in r.get("notes", [])})
    if notes:
        L += ["\n**Caveats recorded by the tools:**\n", _bullets(notes) + "\n"]
    L += ["## Reproducibility\n",
          f"Seed {info['seed']}; dataset snapshot `dataset.pkl`; every command is in `commands.json`. "
          f"`bioagent replay {p.name}` re-executes the locked plan, revision and narrative without the agent.\n"]
    md = "\n".join(L)
    out = p / "report.md"
    out.write_text(md, encoding="utf-8")
    (p / "analysis_plan.md").write_text(plan_markdown(run), encoding="utf-8")
    (p / "methods_summary.md").write_text(methods_markdown(run), encoding="utf-8")
    title = f"bioagent: {info['dataset']}"
    out.with_suffix(".html").write_text(to_html(md, p, title), encoding="utf-8")
    try:
        to_pdf(md, p, title, out.with_suffix(".pdf"))
    except Exception as e:  # keep MD/HTML even if the PDF engine chokes
        (p / "report_pdf_error.txt").write_text(repr(e), encoding="utf-8")
    return out


# ================================================================ HTML / PDF (from mmrl)

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1100px;margin:2em auto;padding:0 16px;
line-height:1.5;color:#1d1d1f;background:#fff} table{border-collapse:collapse;margin:.6em 0;font-size:.85em;display:block;overflow-x:auto}
th,td{border:1px solid #d0d0d5;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#f3f3f6} img{max-width:100%} h1{font-size:1.7em} h2{border-bottom:1px solid #ddd;padding-bottom:.2em}
code{background:#f3f3f6;padding:1px 4px;border-radius:3px} blockquote{color:#555;border-left:3px solid #ccc;margin-left:0;padding-left:1em}
"""


def _inline_images(body: str, base: Path, max_w: float | None = None, max_h: float | None = None) -> str:
    """Replace relative PNG sources by base64 data; with max_w/max_h (points) also set an explicit
    size, for the PDF engine which has no CSS max-width."""

    def inline(m):
        f = base / m.group(1)
        if not f.exists():
            return m.group(0)
        data = f.read_bytes()
        attr = f'src="data:image/png;base64,{base64.b64encode(data).decode()}"'
        if max_w and data[:8] == b"\x89PNG\r\n\x1a\n":
            # PNG header: width/height are big-endian ints at bytes 16-24; 1 px = 0.75 pt at 96 dpi
            w, h = int.from_bytes(data[16:20], "big") * 0.75, int.from_bytes(data[20:24], "big") * 0.75
            s = min(1.0, max_w / w, (max_h or h) / h)
            attr += f' width="{w * s:.0f}" height="{h * s:.0f}"'
        return attr

    return re.sub(r'src="([^"]+\.png)"', inline, body)


def to_html(md: str, base: Path, title: str) -> str:
    import markdown

    body = _inline_images(markdown.markdown(md, extensions=["tables"]), base)
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{title}</title><style>{CSS}</style>"
            f"</head><body>{body}</body></html>")


PDF_CSS = """
@font-face{font-family:DejaVu;src:url("%(regular)s")}
@font-face{font-family:DejaVu;src:url("%(bold)s");font-weight:bold}
@page{size:a4 landscape;margin:1.4cm}
body{font-family:DejaVu;font-size:9pt;line-height:1.35;color:#1d1d1f}
h1{font-size:17pt} h2{font-size:13pt;border-bottom:1px solid #bbb;padding-bottom:2pt;margin-top:14pt}
h3{font-size:11pt}
table{margin:4pt 0}
th,td{border:0.5pt solid #b0b0b8;padding:2pt 3pt;font-size:7pt;text-align:left;vertical-align:top}
th{background-color:#eeeef2}
code{font-family:DejaVu;background-color:#f3f3f6}
ul{list-style-type:none;margin-left:0;padding-left:8pt}
"""
PDF_CONTENT_PT = (842 - 2 * 40, 595 - 2 * 40 - 40)


def _size_columns(m: re.Match) -> str:
    """Column widths proportional to mean cell text length (xhtml2pdf splits evenly otherwise), and a
    repeated header row after page breaks."""
    table = m.group(0)
    rows = re.findall(r"<tr>(.*?)</tr>", table, flags=re.S)
    cells = [re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, flags=re.S) for r in rows]
    k = max((len(c) for c in cells), default=0)
    if k == 0:
        return table
    texts = [[re.sub(r"<[^>]+>", "", c[j]).strip() for c in cells if j < len(c)] for j in range(k)]
    min_pt = [8 + 4.3 * min(30, max((len(w) for t in col for w in t.split()), default=1)) for col in texts]
    want = [max(1.0, min(400.0, sum(len(t) for t in col[1:]) / max(len(col) - 1, 1))) ** 0.8 for col in texts]
    spare = max(0.0, PDF_CONTENT_PT[0] - sum(min_pt))
    widths = [m_ + spare * w_ / sum(want) for m_, w_ in zip(min_pt, want)]
    pct = [100 * x / sum(widths) for x in widths]
    head = rows[0]
    sized = head
    for j, cell in enumerate(re.findall(r"<th[^>]*>", head)):
        sized = sized.replace(cell, f'<th width="{pct[j]:.1f}%">', 1) if j < k else sized
    table = table.replace(head, sized, 1)
    return table.replace("<table>", '<table repeat="1">', 1)


def to_pdf(md: str, base: Path, title: str, out: Path) -> Path:
    import markdown
    from matplotlib import font_manager
    from xhtml2pdf import pisa

    fonts = {k: Path(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=w),
                                           fallback_to_default=False)).as_uri()
             for k, w in (("regular", "normal"), ("bold", "bold"))}
    body = _inline_images(markdown.markdown(md, extensions=["tables"]), base, *PDF_CONTENT_PT)
    body = re.sub(r"<table>.*?</table>", _size_columns, body, flags=re.S)
    body = re.sub(r"<li>\s*<p>(.*?)</p>\s*</li>", r"<li>\1</li>", body, flags=re.S)
    body = body.replace("<li>", "<li>•&nbsp;&nbsp;")
    html = (f"<html><head><meta charset='utf-8'><title>{title}</title><style>{PDF_CSS % fonts}</style>"
            f"</head><body>{body}</body></html>")
    with open(out, "wb") as fh:
        status = pisa.CreatePDF(html, dest=fh, encoding="utf-8")
    if status.err:
        raise RuntimeError(f"PDF conversion reported {status.err} error(s)")
    return out


# ================================================================ export

def export(run, name: str, root: str | None = None) -> Path:
    """Copy the deliverables of a run to <root>/<name>/ (default root: <home>/outputs): the report as
    <name>.md/.html/.pdf, analysis_plan.md, methods_summary.md, evaluation files, figures, and the
    run records needed to audit or replay it (no cached artifacts or model weights)."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"export name must be a plain name, got {name!r}")
    base = Path(root) if root else Path(run.info.get("home", run.path.parent.parent)) / "outputs"
    dst = base / name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for item in ("figures", "inputs", "steps", "custom"):
        if (run.path / item).exists():
            shutil.copytree(run.path / item, dst / item)
    (dst / "evaluation").mkdir()
    for f in ("comparisons.json", "criteria.json"):
        if (run.path / f).exists():
            shutil.copy(run.path / f, dst / "evaluation" / f)
    _metrics_csv(run, dst / "evaluation" / "step_metrics.csv")
    for f in ("run.json", "profile.json", "plan.json", "decisions.json", "commands.json", "budget.json",
              "analysis_plan.md", "methods_summary.md"):
        if (run.path / f).exists():
            shutil.copy(run.path / f, dst / f)
    for ext in ("md", "html", "pdf"):
        if (run.path / f"report.{ext}").exists():
            shutil.copy(run.path / f"report.{ext}", dst / f"{name}.{ext}")
    write_json(dst / "export.json", {"source_run": str(run.path), "exported": time.strftime("%Y-%m-%d %H:%M:%S")})
    return dst


def _metrics_csv(run, out: Path) -> None:
    rows = ["step,tool,metric,value"]
    plan = run.json("plan.json")
    for s in plan["steps"]:
        r = run.step_record(s["id"]) or {}
        for k, v in (r.get("metrics") or {}).items():
            if isinstance(v, (int, float, str)) and not isinstance(v, bool):
                rows.append(f"{s['id']},{s['tool']},{k},{v}")
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
