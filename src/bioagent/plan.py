"""The locked analysis plan and its validator.

The agent writes the plan (JSON) before anything runs; `validate` rejects plans that wire tools
wrongly, use tools the data cannot support, select methods with labels outside prediction tasks,
leave a detected challenge unanswered, or cite evidence the run never computed. After execution only
one revision round is allowed (`revise`), and every change is recorded.

Plan format (see skills/run/reference/plan-schema.md for the agent-facing version)::

    {
      "objective": "<verbatim user objective>",
      "interpretation": "<what the objective asks, in one paragraph>",
      "goals": [{"id": <goal>, "task": <task>, "role": "primary"|"secondary",
                 "question": "...", "hypothesis": "..."}],
      "challenges": [{"id": <challenge id>, "response": "addressed"|"dismissed", "how": "..."}],
      "assumptions": ["..."],
      "not_attempted": [{"goal": <goal>, "reason": "..."}],
      "steps": [{"id": "...", "tool": <tool id> | "custom", "inputs": {slot: ref | {name: ref}},
                 "params": {...}, "serves": ["<goal>/<task>"], "rationale": "...",
                 "evidence": [<evidence keys>], "allow_experimental": false}],
      "comparisons": [{"id": "...", "serves": "<goal>/<task>", "candidates": {name: ref},
                       "baseline": name, "evaluator": <evaluate tool id> | "step_metrics",
                       "evaluator_inputs": {slot: ref}, "evaluator_params": {...},
                       "metrics": [names], "higher_is_better": {name: bool},   # step_metrics only
                       "rule": {"margin": 0.02, "min_wins": "majority"|int},
                       "rationale": "..."}],
      "criteria": [{"id": "...", "goal": <goal>, "key": <evidence key>, "op": ">="|">"|"<="|"<",
                    "target": number | {"key": <evidence key>, "plus": number},
                    "weak_band": number, "description": "..."}],
      "budget_minutes": 25
    }

References: `data:<modality>` (a dataset modality), `<step>` or `<step>.<output>` (a step output),
`select:<comparison>` (the artifact of the comparison's winner).
"""

from __future__ import annotations

import re
from typing import Any

from .registry import GOALS, LABEL_TASKS, facts, load_records, smoke_status, unmet

CUSTOM_PURPOSES = ("adapter", "transform", "summary", "figure")
AUDIT_STAGES = ("describe",)
LABEL_OK_TASKS = LABEL_TASKS | {"augmentation_utility", "marker_annotation"}
ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
# Windows device names: a file called e.g. steps/con.json opens the console and blocks forever
RESERVED_IDS = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


def _bad_id(i) -> bool:
    return not i or not ID_RE.match(i) or i.lower() in RESERVED_IDS


class PlanError(ValueError):
    pass


def _ref_types(ref: str, out_types: dict[str, dict[str, str]], cmp_types: dict[str, set], data_types: dict) -> set:
    if ref.startswith("data:"):
        m = ref[5:]
        if m not in data_types:
            raise PlanError(f"reference {ref!r}: no modality '{m}' (have {list(data_types)})")
        return {data_types[m]}
    if ref.startswith("select:"):
        c = ref[7:]
        if c not in cmp_types:
            raise PlanError(f"reference {ref!r}: no earlier comparison '{c}'")
        return cmp_types[c]
    step, _, out = ref.partition(".")
    if step not in out_types:
        raise PlanError(f"reference {ref!r}: no earlier step '{step}' (steps run in plan order)")
    outs = out_types[step]
    if out:
        if out not in outs:
            raise PlanError(f"reference {ref!r}: step '{step}' has no output '{out}' (outputs: {list(outs)})")
        return {outs[out]}
    return set(outs.values())


def data_types(ds) -> dict[str, str]:
    t = {}
    for name, m in ds.modalities.items():
        t[name] = {"image": "images", "text": "texts", "rna_counts": "counts", "atac_counts": "counts"}.get(m.kind,
                                                                                                           "matrix")
    return t


def validate(plan: dict, ds, profile: dict, strict_smoke: bool = True) -> list[str]:
    """Return a list of warnings; raise PlanError listing every problem found."""
    recs = load_records()
    smoke = smoke_status()
    f = facts(ds)
    errs: list[str] = []
    warns: list[str] = []

    def err(msg):
        errs.append(msg)

    # ---- goals
    goals = plan.get("goals") or []
    served_ok = set()
    if not goals:
        err("plan.goals is empty")
    if goals and not any(g.get("role") == "primary" for g in goals):
        err("one goal must have role 'primary'")
    for g in goals:
        gid, task = g.get("id"), g.get("task")
        if gid not in GOALS:
            err(f"goal {gid!r} is not in the vocabulary {list(GOALS)}")
            continue
        if task not in GOALS[gid]["tasks"]:
            err(f"goal {gid}: task {task!r} not in {GOALS[gid]['tasks']}")
        if task in LABEL_TASKS and not f["labels"]:
            err(f"goal {gid}/{task} needs reference labels and the dataset has none")
        if task == "batch_harmonization" and not f["batch"]:
            err("batch_harmonization needs more than one batch; the profile found a single batch")
        served_ok.add(f"{gid}/{task}")
        for k in ("question",):
            if not g.get(k):
                err(f"goal {gid}/{task}: missing '{k}'")

    # ---- challenges
    answered = {c.get("id"): c for c in plan.get("challenges") or []}
    for c in profile.get("challenges", []):
        if c["severity"] in ("high", "medium") and c["id"] not in answered:
            err(f"challenge {c['id']} ({c['severity']}) is not answered in plan.challenges "
                "(response 'addressed' with how, or 'dismissed' with why)")
    for cid, c in answered.items():
        if c.get("response") not in ("addressed", "dismissed") or not c.get("how"):
            err(f"plan.challenges[{cid}]: needs response addressed|dismissed and a 'how'")

    # ---- steps
    out_types: dict[str, dict[str, str]] = {}
    cmp_types: dict[str, set] = {}
    dtypes = data_types(ds)
    steps = plan.get("steps") or []
    cmps = {c.get("id"): c for c in plan.get("comparisons") or []}
    pending_cmps = dict(cmps)
    used_serves = set()
    seen = set()

    def settle_comparisons():
        # a comparison becomes available as soon as all its candidates exist
        for cid, c in list(pending_cmps.items()):
            refs = list((c.get("candidates") or {}).values())
            try:
                types = set().union(*[_ref_types(r, out_types, cmp_types, dtypes) for r in refs]) if refs else set()
            except PlanError:
                continue
            cmp_types[cid] = types
            del pending_cmps[cid]

    for s in steps:
        settle_comparisons()
        sid = s.get("id")
        if _bad_id(sid):
            err(f"step id {sid!r} must match {ID_RE.pattern} and not be a Windows device name (con, prn, aux, nul, com1, lpt1, ...)")
            continue
        if sid in seen or sid in cmps:
            err(f"duplicate id {sid}")
        seen.add(sid)
        if not s.get("rationale"):
            err(f"step {sid}: missing rationale")
        for sv in s.get("serves") or []:
            used_serves.add(sv)
            if sv not in served_ok:
                err(f"step {sid}: serves {sv!r}, which is not one of the plan's goal/task pairs {sorted(served_ok)}")
        if not s.get("serves"):
            err(f"step {sid}: 'serves' must list at least one goal/task")
        if s.get("tool") == "custom":
            p = s.get("params") or {}
            if p.get("purpose") not in CUSTOM_PURPOSES:
                err(f"step {sid}: custom code purpose must be one of {CUSTOM_PURPOSES} (glue only; never an "
                    "analysis method)")
            if not p.get("script"):
                err(f"step {sid}: custom step needs params.script (path under the run's custom/ folder)")
            ot = p.get("output_type")
            out_types[sid] = {"output": ot} if ot else {}
            continue
        tid = s.get("tool")
        if tid not in recs:
            err(f"step {sid}: unknown tool {tid!r}")
            continue
        rec = recs[tid]
        st = smoke.get(tid, {}).get("status", "untested")
        if st == "failed":
            err(f"step {sid}: tool {tid} failed its smoke test ({smoke[tid].get('error', '')[:200]})")
        elif st != "verified":
            if s.get("allow_experimental"):
                warns.append(f"step {sid}: tool {tid} is {st} (allowed by allow_experimental)")
            elif strict_smoke:
                err(f"step {sid}: tool {tid} is {st}; default plans use verified tools only "
                    "(set allow_experimental with a rationale to override)")
        miss = unmet(rec, f)
        if miss:
            err(f"step {sid}: tool {tid} requires {miss}, which this dataset does not satisfy")
        if rec["uses_labels"] and rec["stage"] not in AUDIT_STAGES:
            tasks = {sv.split("/")[-1] for sv in s.get("serves") or []}
            if not tasks & LABEL_OK_TASKS:
                err(f"step {sid}: {tid} reads reference labels; that is only allowed for {sorted(LABEL_OK_TASKS)} "
                    "or audit (describe) tools — labels are audit-only elsewhere")
        unknown = [k for k in (s.get("params") or {}) if k not in rec["params"]]
        if unknown:
            err(f"step {sid}: unknown params {unknown} for {tid} (known: {list(rec['params'])})")
        # inputs
        ins = s.get("inputs") or {}
        for slot, spec in rec["inputs"].items():
            if slot not in ins:
                if not spec.get("optional"):
                    err(f"step {sid}: missing input '{slot}' for {tid}")
                continue
            refs = ins[slot]
            if spec.get("variadic"):
                if not isinstance(refs, dict) or not refs:
                    err(f"step {sid}: input '{slot}' takes a mapping name -> reference")
                    continue
                items = list(refs.items())
            else:
                if not isinstance(refs, str):
                    err(f"step {sid}: input '{slot}' takes one reference string")
                    continue
                items = [(slot, refs)]
            for nm, r in items:
                try:
                    types = _ref_types(r, out_types, cmp_types, dtypes)
                except PlanError as e:
                    err(f"step {sid}: {e}")
                    continue
                if not types & set(spec.get("types", [])):
                    err(f"step {sid}: input '{slot}' ({nm}={r}) is {sorted(types)}, {tid} accepts {spec.get('types')}")
        for slot in ins:
            if slot not in rec["inputs"]:
                err(f"step {sid}: {tid} has no input slot '{slot}' (slots: {list(rec['inputs'])})")
        out_types[sid] = dict(rec["outputs"])
    settle_comparisons()

    # ---- comparisons
    for cid, c in cmps.items():
        if _bad_id(cid):
            err(f"comparison id {cid!r} must match {ID_RE.pattern} and not be a Windows device name (con, prn, aux, nul, com1, lpt1, ...)")
        if cid in pending_cmps:
            err(f"comparison {cid}: candidates reference steps that do not exist")
            continue
        cands = c.get("candidates") or {}
        if len(cands) < 2:
            err(f"comparison {cid}: needs at least two candidates")
        if c.get("baseline") not in cands:
            err(f"comparison {cid}: baseline {c.get('baseline')!r} must be one of the candidates")
        sv = c.get("serves", "")
        used_serves.add(sv)
        if sv not in served_ok:
            err(f"comparison {cid}: serves {sv!r} is not a plan goal/task")
        task = sv.split("/")[-1]
        ev = c.get("evaluator")
        if ev == "step_metrics":
            if not c.get("metrics") or not c.get("higher_is_better"):
                err(f"comparison {cid}: step_metrics needs 'metrics' and 'higher_is_better'")
            else:
                # the runner reads a per-metric direction; a bare bool used to pass here and crash execute
                hib = c["higher_is_better"]
                if not isinstance(hib, dict) or not all(isinstance(v, bool) for v in hib.values()):
                    err(f"comparison {cid}: higher_is_better must map each metric to true/false, "
                        f"e.g. {{\"{c['metrics'][0]}\": true}}")
                else:
                    missing = [m for m in c["metrics"] if m not in hib]
                    if missing:
                        err(f"comparison {cid}: higher_is_better has no direction for {missing}")
            for nm, r in cands.items():
                if r.startswith(("data:", "select:")):
                    err(f"comparison {cid}: step_metrics candidates must be step references ({nm}={r})")
        elif ev in recs:
            er = recs[ev]
            if er["stage"] != "evaluate":
                err(f"comparison {cid}: evaluator {ev} is not an evaluate-stage tool")
            if er["uses_labels"] and task not in LABEL_TASKS:
                err(f"comparison {cid}: evaluator {ev} uses reference labels, which may only select methods for "
                    f"{sorted(LABEL_TASKS)}; use a label-free evaluator (labels stay audit-only)")
            slot = next((k for k, v in er["inputs"].items() if v.get("variadic")), None)
            if slot is None:
                err(f"comparison {cid}: evaluator {ev} has no variadic candidates slot")
            else:
                ok = set(er["inputs"][slot].get("types", []))
                for nm, r in cands.items():
                    try:
                        t = _ref_types(r, out_types, cmp_types, dtypes)
                    except PlanError as e:
                        err(f"comparison {cid}: {e}")
                        continue
                    if not t & ok:
                        err(f"comparison {cid}: candidate {nm} is {sorted(t)}, evaluator {ev} accepts {sorted(ok)}")
            for slot2, r in (c.get("evaluator_inputs") or {}).items():
                if slot2 not in er["inputs"]:
                    err(f"comparison {cid}: evaluator {ev} has no input '{slot2}'")
                    continue
                try:
                    t = _ref_types(r, out_types, cmp_types, dtypes)
                    if not t & set(er["inputs"][slot2].get("types", [])):
                        err(f"comparison {cid}: evaluator input {slot2}={r} has type {sorted(t)}")
                except PlanError as e:
                    err(f"comparison {cid}: {e}")
            unknown = [k for k in (c.get("evaluator_params") or {}) if k not in er["params"]]
            if unknown:
                err(f"comparison {cid}: unknown evaluator params {unknown}")
        else:
            err(f"comparison {cid}: evaluator {ev!r} is neither 'step_metrics' nor an evaluate-stage tool")
        rule = c.get("rule") or {}
        if not isinstance(rule.get("margin", 0.0), (int, float)):
            err(f"comparison {cid}: rule.margin must be a number")
        if not c.get("rationale"):
            err(f"comparison {cid}: missing rationale")

    for g in goals:
        key = f"{g.get('id')}/{g.get('task')}"
        if key in served_ok and key not in used_serves:
            err(f"goal {key} is not served by any step or comparison")

    # ---- criteria
    known_heads = set(out_types) | {"profile", "challenge", "cmp", "custom"}
    for cr in plan.get("criteria") or []:
        cid = cr.get("id")
        if cr.get("op") not in (">=", ">", "<=", "<"):
            err(f"criterion {cid}: op must be one of >=, >, <=, <")
        for k in [cr.get("key")] + ([cr["target"]["key"]] if isinstance(cr.get("target"), dict) else []):
            if not k or k.split(".")[0] not in known_heads:
                err(f"criterion {cid}: key {k!r} must start with a step id, 'cmp', 'profile' or 'challenge'")
        if not isinstance(cr.get("target"), (int, float, dict)):
            err(f"criterion {cid}: target must be a number or {{key, plus}}")
    if not plan.get("criteria"):
        err("plan.criteria is empty: pre-register at least one pass/fail criterion per primary goal")

    # ---- evidence keys that can already resolve (profile / challenge)
    chal_ids = {c["id"] for c in profile.get("challenges", [])}
    for s in steps:
        for k in s.get("evidence") or []:
            head = k.split(".")[0]
            if head == "profile":
                from .keys import _walk

                try:
                    _walk(profile, k.split(".")[1:], k)
                except KeyError as e:
                    err(f"step {s.get('id')}: {e}")
            elif head == "challenge" and k.split(".")[1] not in chal_ids:
                err(f"step {s.get('id')}: evidence {k!r} names no detected challenge")
    if errs:
        raise PlanError("plan rejected:\n- " + "\n- ".join(errs))
    return warns
