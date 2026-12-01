# Writing the report narrative

`BA report` builds the factual sections from the run files: goals, data profile, challenges with their evidence and the plan's response, the step table, every comparison (candidates, baseline, metrics, decision), per-goal metrics/tables/figures, the criteria table, the methods summary, the decision log and tool caveats. It also writes `analysis_plan.md` and `methods_summary.md`. You write the interpretive sections as JSON; all keys are required.

**Numbers:** write every number as an evidence token: `[[cmp.joint.wnn.stability_ari]]`, `[[leiden_joint.n_clusters]]`, `[[label_audit_joint.ari]]`, `[[retrieval_test.mean_r10|pct]]` (percent). The renderer substitutes the value and rejects tokens that do not resolve, and rejects decimal numbers or percentages typed directly. Find keys with `BA show --run <run_dir> <step>` (metrics) and `BA show --run <run_dir> cmp:<id>`.

```json
{
  "summary": "5-7 sentences: data, objective, the challenges that shaped the plan, what was selected vs which baseline and by how much, the headline findings per primary goal, criteria outcome, main caveat",
  "objective_interpretation": "how the objective was mapped onto goals/tasks (primary, secondary), what was not attempted and why, assumptions",
  "data_and_challenges": "what the profile showed and how each important challenge changed the plan (cite the triggering values)",
  "strategy": "why this chain of tools: which earlier-agent methods (dimension reduction, generative, multimodal) were used for what, what each comparison tests, which baselines, what was considered and rejected",
  "results": {"<goal id>": "findings for that goal with numbers and what the figures show", "...": "..."},
  "evaluation": "criteria outcomes, selection outcomes (including 'baseline kept'), validation vs test, stress tests vs real validation, revision and its effect",
  "conclusions": ["3-6 bullets, each tied to a number"],
  "recommendations": ["what to use for which purpose and what to do next (e.g. more donors, wet-lab validation, a different encoder)"],
  "limitations": ["of this run (single donor, label provenance, pretraining overlap, budget cuts) and of the agent"]
}
```

Checklist:
- **Integration value:** compare the joint representation with each single modality on the same metrics; differences under the margin are inconclusive.
- **Labels:** reference labels are audit-only; say where they came from (e.g. GLUE annotations are model-derived, not ground truth) and how many samples matched.
- **Statistics:** single sample/donor means p-values are descriptive; peak-gene links are correlational.
- **Stress tests:** injected-anomaly AUROCs show the scorer can detect synthetic corruption, not that flagged real samples are errors.
- **Retrieval:** selected on validation, reported on test once; exact-pair retrieval penalizes semantically valid alternatives.
- **Scope of claims:** a negative result covers only the methods and settings actually run. Write "CCA (d 64) and one contrastive setting did not beat frozen", not "alignment is not warranted". A trained challenger that never improved its validation loss (`best_epoch` 0) was untested: say so, and that it fell back to its initial map.
- **Heritage:** for each earlier-agent method used, say whether it beat its baseline; a baseline win is a result.
- **Recommendation:** which representation/method to use for which purpose and what would most improve confidence.
