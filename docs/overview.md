# bioagent overview

Current state of the implemented system. Project intent: `plans/notes.md`. Tool authoring contract:
`docs/tool-authoring.md`.

## Components

| Component | Where | Role |
|---|---|---|
| Plugin skill | `skills/run/SKILL.md` + `reference/` (decision guide, plan schema, report guide) | Claude as decision maker: interprets the objective, answers challenges, writes the plan, inspects results, revises once, writes the narrative |
| Headless launcher | `src/bioagent/launch.py` | One command: `claude -p "/bioagent:run ..."` with the plugin, model pinned (`claude-opus-5-5`), questions off, only toolkit/file tools allowed; transcript + cost summary |
| CLI | `cli.py` | `init, registry, plan, execute, show, revise, note, status, report, replay, smoke`; JSON after `=== RESULT ===` |
| Data | `data.py` | Built-ins `pbmc_multiome`, `roco`, `synthetic` (from mmrl) + `.h5mu/.h5ad/.h5/.npz/.csv/.tsv/.parquet`, `.h5ad` folders, image folders; seeded splits |
| Profiler | `profile.py` | Profile + deterministic challenge detectors; each challenge cites evidence keys and thresholds and lists remedies |
| Registry | `registry.py`, `registry/*.yaml`, `registry/smoke_status.json` | Goal/task vocabulary, capability records (typed inputs/outputs, goals with role, requirements, challenges addressed, label use, cost, heritage), smoke status |
| Tool contract | `core.py`, `invoke.py` | Typed artifacts, `@tool` functions, contract checks on every call |
| Tools | `tools/*.py` | 69 package-based tools in 7 families (below) |
| Plan validator | `plan.py` | Rejects wrong wiring, unknown params/goals, unmet requirements, label use outside prediction tasks, unanswered challenges, untested tools, missing criteria |
| Runner | `runner.py`, `_worker.py` | One subprocess per step/evaluator with wall-clock caps and budget accounting; comparisons with the margin selection rule; `select:` references; criteria checks; resumable |
| Evidence keys | `keys.py` | Names for every computed number; decision log, criteria and narrative may cite numbers only through keys that resolve |
| Report | `report.py` | Factual sections from run files + agent narrative with `[[key]]` tokens (bare numbers rejected) -> MD/HTML/PDF, `analysis_plan.md`, `methods_summary.md`; export to `outputs/<name>/` |
| Glue code | `custom_api.py` | Agent-written scripts limited to adapter/transform/summary/figure, 2 attempts x 10 min |
| Smoke tests | `smoke.py` | Every tool on a small subsample (synthetic, 500 PBMC cells, 100 ROCO pairs) in a subprocess, 2-minute cap |

## Tool families

| Family | Heritage | Tools |
|---|---|---|
| `common` | new | `knn_graph`, `leiden` |
| `singlecell` | new (+ `pca` from dr) | `qc_metrics`, `normalize_hvg`, `pca`, `tfidf_lsi`, `concat_fusion`, `wnn`, `markers`, `marker_annotation`, `peak_gene_links`, `graph_compare` (evaluator), `label_audit` |
| `imagetext` | new / mmrl | `clip_encode`, `view`, `cca_align`, `contrastive_align`, `retrieval_compare` (evaluator), `retrieval_test`, `near_duplicates`, `pair_discordance`, `topic_model`, `term_enrichment`, `cluster_topic_agreement` |
| `predict` | new / mmrl | `classify`, `classify_compare` (evaluator, label-using) |
| `dr` | dr-agent | `umap`, `tsne`, `pacmap`, `phate`, `mds`, `kernel_pca`, `isomap`, `laplacian_eigenmaps`, `diffusion_map`, `viz_rank` (evaluator), `viz_plot` |
| `mmrl_methods` | mmrl | SSL (`simclr`, `moco`, `byol`, `simsiam`, `mae`), supervised DR (`pls`, `sir`, `save`, `spca`, `nca`), contrastive DR (`cpca`, `pcpca`, `clvm`), graph AEs (`gcn`, `gat`), fusions (`dcca`, `clip_fusion`, `vicreg_fusion`, `barlow_fusion`, `mvae_fusion`) |
| `gen` | genagent | encoders (`scvi_encode`, `ppca_encode`, `cvae_encode`, `gplvm_encode`), atypicality scorers with stress tests (`ppca_score`, `flow_score`, `vae_score`, `knn_score`, `scvi_score`), `scanvi_transfer`, `augment_ablation`, `synthesize` (generators: cvae, ctgan, tvae, gan, ddpm, flow, ppca) |

## Workflow

`init` (profile + challenges) -> agent maps objective to goals/tasks -> `registry --run` -> agent writes
plan (steps, comparisons with baselines and margins, pre-registered criteria, challenge responses) ->
`plan` (validate + lock) -> `execute` -> agent inspects (`show`, figures) -> optional single `revise` +
`execute` -> `note` decisions with evidence -> narrative -> `report` (+ export).

Run directory = the only state (`run.py` docstring lists the files); `replay` re-executes a run's
locked plan, revision and narrative without the agent.

## Key assumptions and rules

- Goals: `structure_discovery`, `integration`, `cross_modal_relation`, `prediction_annotation`,
  `differential_characterization`, `atypicality`, `controlled_synthesis` (optional); QC is a gate.
- Reference labels are audit-only except for `classification`/`label_transfer` (and the augmentation
  ablation); selection evaluators that read labels are refused elsewhere.
- Selection: a challenger replaces the baseline only by winning a majority of the declared metrics by
  more than the declared margin; ties keep the baseline.
- Generative and density models run on embeddings (PCA/LSI/CLIP), scVI on RNA counts; never on pixels
  or raw peaks.
- Atypicality scorers are compared on a synthetic stress test (`stress_auroc`), reported as such.

## Limitations

- Tools are validated on the two demo datasets plus synthetic data; other formats rely on the generic
  loaders and the glue-code adapter.
- The PBMC marker panel was revised once during development after inspecting agreement with the GLUE
  labels (NK markers made NK-specific); annotation accuracy against GLUE is therefore not a fully
  independent estimate.
- `trimap` (dr-agent) is not ported (needs a `--no-deps` install). muon's WNN recompiles a numba kernel
  on every call (~30-45 s overhead).
- Single seed per run; selection margins guard against, but do not quantify, run-to-run variance.
