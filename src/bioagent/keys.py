"""Evidence keys: stable names for every number a run computed.

The decision log, the plan's evidence fields, the pre-registered criteria and the report narrative
cite numbers only through these keys; a key the run never computed is an error, so nothing in the
report can be a number the agent made up.

Forms::

    profile.<dotted.path>                 profile.json (e.g. profile.modalities.atac.fraction_zero)
    challenge.<id>.<field>                a detected challenge (e.g. challenge.class_imbalance.value)
    <step_id>.<metric>[.<sub>]            metric of an executed step (e.g. leiden_wnn.n_clusters)
    cmp.<comparison_id>.selected          winner of a comparison
    cmp.<comparison_id>.<cand>.<metric>   a candidate's metric in a comparison
    criterion.<id>.<field>                outcome of a pre-registered criterion (status, value, target)
    custom.<name>.<metric>                metric written by a glue script
"""

from __future__ import annotations

from typing import Any


def _walk(obj: Any, parts: list[str], key: str) -> Any:
    for p in parts:
        if isinstance(obj, dict) and p in obj:
            obj = obj[p]
        elif isinstance(obj, list) and p.isdigit() and int(p) < len(obj):
            obj = obj[int(p)]
        else:
            raise KeyError(f"evidence key {key!r} does not resolve (no '{p}')")
    return obj


def resolve(run, key: str) -> Any:
    parts = key.split(".")
    head, rest = parts[0], parts[1:]
    if head == "profile":
        return _walk(run.json("profile.json", {}), rest, key)
    if head == "challenge":
        chal = {c["id"]: c for c in run.json("profile.json", {}).get("challenges", [])}
        return _walk(chal, rest, key)
    if head == "cmp":
        cmps = run.json("comparisons.json", {})
        if len(rest) >= 2 and rest[0] in cmps and rest[1] not in cmps[rest[0]]:
            per = cmps[rest[0]].get("per_candidate", {})
            return _walk(per, rest[1:], key)
        return _walk(cmps, rest, key)
    if head == "criterion":
        crit = {c["id"]: c for c in run.json("criteria.json", {}).get("criteria", [])}
        return _walk(crit, rest, key)
    if head == "custom":
        return _walk(run.json("custom/metrics.json", {}), rest, key)
    rec = run.step_record(head)
    if rec is None:
        raise KeyError(f"evidence key {key!r}: no executed step '{head}'")
    if rec.get("status") != "ok":
        raise KeyError(f"evidence key {key!r}: step '{head}' did not succeed ({rec.get('status')})")
    return _walk(rec.get("metrics", {}), rest, key)


def try_resolve(run, key: str) -> tuple[bool, Any]:
    try:
        return True, resolve(run, key)
    except KeyError as e:
        return False, str(e)
