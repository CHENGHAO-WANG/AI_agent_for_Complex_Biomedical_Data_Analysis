"""Core loop: registry consistency, plan validation rules, execution, selection, evidence keys, report."""

import json

import pytest

from bioagent import pipeline as P
from bioagent.plan import PlanError
from bioagent.registry import load_records, load_tools, schema_problems
from bioagent.run import Run
from bioagent.runner import execute, select_winner


def test_registry_records_match_functions():
    recs = load_records()
    assert schema_problems(recs) == []
    tools = load_tools(recs)
    assert set(recs) <= set(tools), set(recs) - set(tools)
    assert set(tools) <= set(recs), set(tools) - set(recs)


def test_select_winner_keeps_baseline_on_small_gains():
    per = {"base": {"a": 0.50, "b": 0.50}, "x": {"a": 0.51, "b": 0.60}, "y": {"a": 0.60, "b": 0.60}}
    hi = {"a": True, "b": True}
    assert select_winner(per, hi, ["a", "b"], "base", 0.02)["selected"] == "y"
    per["y"] = {"a": 0.51, "b": 0.49}
    per["x"] = {"a": 0.505, "b": 0.51}
    assert select_winner(per, hi, ["a", "b"], "base", 0.02)["selected"] == "base"


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    res = P.init_run("synthetic", "find groups", None, 5, 0, True, home=str(home))
    return res["run_dir"]


def _plan(**over):
    plan = {"objective": "find groups", "interpretation": "cluster",
            "goals": [{"id": "structure_discovery", "task": "clustering", "role": "primary", "question": "q"}],
            "challenges": [],
            "steps": [
                {"id": "emb", "tool": "custom", "params": {"script": "custom/to_emb.py", "purpose": "transform",
                                                          "output_type": "embedding", "inputs": {"x": "data:m1"}},
                 "serves": ["structure_discovery/clustering"], "rationale": "wrap"},
                {"id": "g", "tool": "knn_graph", "inputs": {"embedding": "emb"},
                 "serves": ["structure_discovery/clustering"], "rationale": "graph"},
                {"id": "l05", "tool": "leiden", "inputs": {"graph": "g"}, "params": {"resolution": 0.5},
                 "serves": ["structure_discovery/clustering"], "rationale": "coarse"},
                {"id": "l2", "tool": "leiden", "inputs": {"graph": "g"}, "params": {"resolution": 2.0},
                 "serves": ["structure_discovery/clustering"], "rationale": "fine"}],
            "comparisons": [{"id": "res", "serves": "structure_discovery/clustering",
                             "candidates": {"coarse": "l05", "fine": "l2"}, "baseline": "coarse",
                             "evaluator": "step_metrics", "metrics": ["n_clusters"],
                             "higher_is_better": {"n_clusters": True}, "rule": {"margin": 1}, "rationale": "t"}],
            "criteria": [{"id": "c1", "goal": "structure_discovery", "key": "l05.n_clusters", "op": ">=",
                          "target": 2}]}
    plan.update(over)
    return plan


def _write(tmp_path, plan):
    f = tmp_path / "plan.json"
    f.write_text(json.dumps(plan))
    return str(f)


def test_plan_rejects_bad_wiring_and_unknown_goal(run_dir, tmp_path):
    bad = _plan()
    bad["steps"][2]["inputs"] = {"graph": "emb"}          # embedding into a graph slot
    bad["goals"].append({"id": "magic", "task": "x", "role": "secondary", "question": "?"})
    with pytest.raises(PlanError) as e:
        P.set_plan(Run(run_dir), _write(tmp_path, bad), strict_smoke=False)
    assert "accepts ['graph']" in str(e.value) and "magic" in str(e.value)


def test_plan_rejects_bool_higher_is_better(run_dir, tmp_path):
    # a bare bool used to pass validation and crash execute in select_winner (ROCO run, 2026-11-30)
    bad = _plan()
    bad["comparisons"][0]["higher_is_better"] = True
    with pytest.raises(PlanError) as e:
        P.set_plan(Run(run_dir), _write(tmp_path, bad), strict_smoke=False)
    assert "must map each metric" in str(e.value)
    bad["comparisons"][0]["higher_is_better"] = {"other": True}
    with pytest.raises(PlanError) as e:
        P.set_plan(Run(run_dir), _write(tmp_path, bad), strict_smoke=False)
    assert "no direction for ['n_clusters']" in str(e.value)


def test_plan_rejects_label_evaluator_outside_prediction(run_dir, tmp_path):
    if "classify_compare" not in load_records():
        pytest.skip("prediction family not installed")
    bad = _plan()
    bad["comparisons"][0].update(evaluator="classify_compare", candidates={"a": "emb", "b": "emb"}, baseline="a")
    with pytest.raises(PlanError) as e:
        P.set_plan(Run(run_dir), _write(tmp_path, bad), strict_smoke=False)
    assert "audit-only" in str(e.value)


def test_execute_select_criteria_and_evidence(run_dir, tmp_path):
    run = Run(run_dir)
    (run.path / "custom").mkdir(exist_ok=True)
    (run.path / "custom" / "to_emb.py").write_text(
        "import numpy as np\nfrom bioagent.custom_api import inputs, emit, metric\nfrom bioagent.core import Artifact\n"
        "X = inputs()['x'].data\nemit(Artifact('embedding', np.asarray(X, np.float32)))\nmetric('p', X.shape[1])\n")
    P.set_plan(run, _write(tmp_path, _plan()), strict_smoke=False)
    res = execute(run)
    assert res["failed"] == [] and res["comparisons"]["res"]["selected"] == "fine"
    assert res["criteria"]["pass"] == 1
    d = run.log_decision("select", "fine", "more clusters", ["l2.n_clusters", "cmp.res.selected"])
    assert d["evidence"]["cmp.res.selected"] == "fine"
    with pytest.raises(KeyError):
        run.log_decision("x", "y", "z", ["l2.made_up_metric"])
    # report: tokens resolve, bare numbers are refused
    from bioagent.report import NarrativeError, render

    nar = {k: "text [[l2.n_clusters]]" for k in ("summary", "objective_interpretation", "data_and_challenges",
                                                 "strategy", "evaluation")}
    nar.update(results={"structure_discovery": "ok"}, conclusions=["c"], recommendations=["r"], limitations=["l"])
    f = tmp_path / "nar.json"
    f.write_text(json.dumps(nar))
    out = render(run, str(f))
    assert out.exists() and (run.path / "analysis_plan.md").exists()
    nar["summary"] = "the ARI was 0.73"
    f.write_text(json.dumps(nar))
    with pytest.raises(NarrativeError):
        render(run, str(f))
