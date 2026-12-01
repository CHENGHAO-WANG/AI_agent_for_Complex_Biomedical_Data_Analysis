# Plan format

`BA plan` validates this JSON and locks it. Every problem is listed at once; fix and resubmit.

```json
{
  "objective": "<verbatim objective>",
  "interpretation": "<one paragraph: what is being asked, primary vs secondary, assumptions>",
  "goals": [
    {"id": "integration", "task": "modality_fusion", "role": "primary",
     "question": "Does combining RNA and ATAC recover populations better than either alone?",
     "hypothesis": "A joint graph is more stable and agrees with both modalities better than RNA-only"}
  ],
  "challenges": [
    {"id": "high_sparsity__atac", "response": "addressed", "how": "step lsi_atac (TF-IDF + LSI)"},
    {"id": "class_imbalance", "response": "dismissed", "how": "no classification goal; labels audit-only"}
  ],
  "assumptions": ["single donor: marker tests are descriptive"],
  "not_attempted": [{"goal": "atypicality", "reason": "out of budget"}],
  "steps": [
    {"id": "norm_rna", "tool": "normalize_hvg", "inputs": {"counts": "data:rna"}, "params": {"n_hvg": 2000},
     "serves": ["integration/modality_fusion"], "rationale": "RNA is sparse and wide",
     "evidence": ["profile.modalities.rna.fraction_zero"]},
    {"id": "pca_rna", "tool": "pca", "inputs": {"matrix": "norm_rna"}, "serves": ["integration/modality_fusion"],
     "rationale": "linear baseline representation"},
    {"id": "g_rna", "tool": "knn_graph", "inputs": {"embedding": "pca_rna"}, "serves": ["integration/modality_fusion"],
     "rationale": "RNA-only baseline graph"},
    {"id": "wnn", "tool": "wnn", "inputs": {"a": "pca_rna", "b": "lsi_atac"}, "serves": ["integration/modality_fusion"],
     "rationale": "weighted nearest neighbours for paired modalities"},
    {"id": "clusters", "tool": "leiden", "inputs": {"graph": "select:joint"}, "params": {"resolution": 0.8},
     "serves": ["structure_discovery/clustering"], "rationale": "cluster on the selected graph"}
  ],
  "comparisons": [
    {"id": "joint", "serves": "integration/modality_fusion",
     "candidates": {"rna_only": "g_rna", "atac_only": "g_atac", "concat": "g_concat", "wnn": "wnn"},
     "baseline": "concat", "evaluator": "graph_compare",
     "evaluator_inputs": {"rna": "pca_rna", "atac": "lsi_atac", "counts": "data:rna"},
     "metrics": ["stability_ari", "balanced_agreement", "heldout_modality_r2"],
     "rule": {"margin": 0.02, "min_wins": "majority"},
     "rationale": "label-free comparison on a common kNN-graph artifact"}
  ],
  "criteria": [
    {"id": "joint_beats_rna", "goal": "integration", "key": "cmp.joint.wnn.balanced_agreement", "op": ">",
     "target": {"key": "cmp.joint.rna_only.balanced_agreement", "plus": 0.02}, "weak_band": 0.02,
     "description": "joint graph agrees with both modalities better than RNA-only"}
  ],
  "budget_minutes": 25
}
```

Field rules:
- `id`s: letters, digits, underscores, not a Windows device name (`con`, `prn`, `aux`, `nul`, `com1`, `lpt1`...); unique across steps and comparisons; steps run in the listed order.
- References: `data:<modality>`, `<step>` (its first output) or `<step>.<output>`, `select:<comparison>`.
- `inputs` slots and `params` must match the tool's registry entry; variadic slots take `{name: ref}`.
- `serves` entries are `<goal>/<task>` pairs from `goals`; every goal must be served.
- A step with `"tool": "custom"` needs `params.script` (under `custom/`), `params.purpose` (adapter|transform|summary|figure), `params.output_type` if it emits an artifact, and `params.inputs` ({name: ref}).
- `allow_experimental: true` (with a rationale) is needed for tools whose smoke status is not `verified`.
- Criteria `key`/`target.key` use evidence keys: `<step>.<metric>`, `cmp.<id>.<candidate>.<metric>`, `cmp.<id>.selected`, `profile.<path>`.

## Revision (one round)

```json
{
  "rationale": "criterion joint_beats_rna failed; WNN neighbourhoods were dominated by RNA, so try ...",
  "triggered_by": ["joint_beats_rna"],
  "replace_steps": [ {<full step with the same id and new params>} ],
  "add_steps": [ {<new step>} ],
  "add_comparisons": [], "replace_comparisons": [], "add_criteria": []
}
```

Changed steps and everything downstream are re-run by the next `execute`; the original results stay in the report's revision note.
