# Decision guide

How to turn a profile, its challenges and an objective into a locked plan. Tools are listed by `BA registry --run <run_dir>`; this guide says when to reach for which.

## 1. From objective to goals

Goals are questions, never methods. Map the objective's verbs onto the vocabulary; one goal is primary (the deliverable), the others secondary.

| Objective words | Goal / task |
|---|---|
| populations, subtypes, groups, clusters, structure, heterogeneity, themes, explore | `structure_discovery` / `clustering` (omics, images), `topic_discovery` (texts) |
| compare visualizations / embeddings, "which 2-D map" | `structure_discovery` / `representation_benchmark` |
| combine, integrate, joint, "does adding modality B help" | `integration` / `modality_fusion` (`batch_harmonization` only with > 1 batch) |
| link, associate, regulatory, correspond, align, match, retrieve | `cross_modal_relation` / `feature_association` (features, e.g. peak-gene) or `instance_retrieval` (pairs, e.g. image-caption) |
| predict, classify, identify type, annotate | `prediction_annotation` / `classification` (learned, needs labels), `label_transfer` (scANVI), `marker_annotation` (prior knowledge, no labels) |
| markers, characterize, differ, enriched, distinguish | `differential_characterization` / `group_markers` (omics), `topic_prevalence` (texts across groups) |
| unusual, outlier, atypical, low quality, mismatch, discordant, flag | `atypicality` / `unusual_content` (one modality) or `pair_discordance` (between modalities) |
| simulate, synthesize, augment, generate | `controlled_synthesis` (optional; only if asked) |

Rules:
- A method named by the user ("use UMAP") constrains a step of the matching goal; it is not a goal.
- If a goal needs something the data lacks (labels, batches, intervals, two modalities), put it in `not_attempted` with the reason; the validator also refuses it.
- Prefer 3-5 goals executed well over 7 executed thinly; list the rest as `not_attempted` ("out of budget").
- `differential_characterization` needs groups: chain it after a `structure_discovery` clustering (or use given labels and say so).

## 2. Challenges change the plan

Every high/medium challenge must be answered in `plan.challenges`. Typical responses:

| Challenge | Plan response |
|---|---|
| `high_sparsity` (ATAC) | `tfidf_lsi` instead of PCA on counts; never feed raw peaks to dense or generative methods |
| `high_sparsity` / `high_dimensional` (RNA) | `normalize_hvg` (HVGs, log-normalize) then `pca`; scVI (`scvi_encode`) as a count-aware challenger |
| `atac_depth_confound` | `tfidf_lsi` with `drop_first: "auto"` (drops LSI-1 when it tracks depth); cite the profile value |
| `library_size_heterogeneity`, `qc_outliers` | `qc_metrics` as the QC gate; keep cells, report flagged ones; relate atypicality scores to QC (`qc` input) |
| `paired_multimodal` | compare joint vs single-modality representations on the same evaluator (RNA-only and ATAC-only, or image-only/text-only, are baselines) |
| `single_batch` | no batch harmonization; marker tests are descriptive (state it) |
| `class_imbalance`, `rare_classes` | macro-F1 / balanced accuracy; per-class F1; `augment_ablation` only as an ablation |
| `label_text_leakage` | predict labels from images only; cluster images on image-only embeddings before `term_enrichment` |
| `unstructured_modality` | `clip_encode` first; everything downstream runs on embeddings |
| `pretraining_overlap` | report as a limitation; prefer conclusions that compare methods on the same encoder |
| `reference_labels_available` | labels are audit-only (`label_audit`), except for `classification` / `label_transfer` |
| `small_n` | linear methods and baselines; skip deep generative/contrastive training |

## 3. Wiring patterns

Artifact types decide what can follow what (`counts`, `matrix`, `embedding`, `paired_embedding`, `graph`, `viz2d`, `labels`, `scores`, `table`). `viz2d` is for figures only: never cluster or evaluate on it.

**Paired omics (e.g. RNA + ATAC):**
`qc_metrics(rna)` → `normalize_hvg(rna)` → `pca` ; `tfidf_lsi(atac)` ; joint candidates: `concat_fusion(pca, lsi)` → `knn_graph`, `wnn(pca, lsi)`, optionally a fusion from the multimodal heritage (`dcca`, `clip_fusion`, `mvae_fusion`) and scVI as RNA encoder ; comparison `graph_compare` over {rna-only graph, atac-only graph, concat, wnn, ...} with `rna`/`atac` reference embeddings and RNA `counts` (label-free) → `leiden(select:...)` → `markers`, `marker_annotation` → `label_audit` (audit vs reference labels) ; `peak_gene_links` (feature association) ; atypicality: `knn_score` (baseline) vs `ppca_score` / `flow_score` / `vae_score` on the selected embedding, compared with `step_metrics` on `stress_auroc`, plus `qc` correlation ; visualization: `umap`/`tsne`/`pacmap`/`phate` on the selected embedding, compared by `viz_rank` against the analytical embedding.

**Image + text pairs:**
`clip_encode(images, texts)` → `near_duplicates(image view)` ; retrieval candidates: frozen pairs (baseline), `cca_align`, `contrastive_align` → `retrieval_compare` (validation split) → `retrieval_test(select:...)` (test split, once) ; structure: `view(image)` → `knn_graph` → `leiden` ; `topic_model(texts)` → `cluster_topic_agreement` ; `term_enrichment(texts, image clusters)` ; prediction: `classify(view image)` vs another feature set via `classify_compare` ; atypicality: `pair_discordance(select:...)` (stress test) and an unusual-content scorer on the image view.

**Single modality / tabular:** `pca` or `normalize_hvg`→`pca` → structure (Leiden; DR benchmark) → characterization → prediction if labels → atypicality.

## 4. Comparisons and selection

- Declare a comparison wherever a choice affects the answer: representation for clustering, integration method, alignment for retrieval, anomaly scorer, 2-D layout for figures.
- Always include the simplest reasonable baseline as `baseline` (PCA / concat / frozen encoder / `knn_score` / logistic regression). Heritage methods (earlier agents) enter as challengers with a stated reason.
- Evaluator: the registered `evaluate` tool for that task (`graph_compare`, `retrieval_compare`, `viz_rank`, `classify_compare`), or `step_metrics` when candidates report a comparable metric themselves (e.g. `stress_auroc` of anomaly scorers).
- Label-using evaluators (`classify_compare`) may only select for `classification` / `label_transfer`; the validator refuses them elsewhere.
- `rule.margin`: 0.02 for metrics on a 0-1 scale (ARI, AUROC, recall, F1) unless you justify otherwise; `min_wins` defaults to a majority of the listed metrics. The baseline is kept on ties: say so in the report as a finding, not a failure.
- Downstream steps take `select:<comparison>` so they use the winner.
- **A trained challenger that never left its start was not tested.** If a trained challenger's validation loss never improved (e.g. `contrastive_align` with `best_epoch` = 0: it returns its initial map, so its scores equal the frozen baseline), the comparison only tested its initialization with one setting. A different parameter could fix that, so it qualifies for the revision round: replace the step once with a more conservative setting, e.g. `lr` 1e-5, `weight_decay` 0.1, `hidden` 64 (train loss falling while validation stays flat is overfitting, so shrink and regularize rather than train longer). If you decline, the report must say the trained challenger was untested, not that it lost.

## 5. Criteria (pre-registered)

At least one per primary goal, set before execution, with a target that would make the answer meaningful:
- vs chance or a null: `retrieval_test.mean_r10` `>` `{key: retrieval_test.random_r10, plus: 0.1}`; `peak_gene_links.median_r_sig` `>` `{key: peak_gene_links.null_median_r, plus: 0.05}`.
- vs a baseline: `cmp.<id>.<candidate>.<metric>` against the baseline candidate's value.
- vs an absolute floor: `label_audit_x.ari` `>=` 0.5 with `weak_band` 0.1.
Use keys of steps in your plan (the validator checks the step ids; the runner resolves values after execution).

## 6. Labels, splits, leakage

- Methods are fitted on the training split; selection uses validation (retrieval) or label-free metrics; the test split is reported once (`retrieval_test`, `classify` test metrics).
- Reference labels never choose a method outside prediction tasks; report agreement with them through `label_audit`.
- Never predict a label from a modality it was derived from.

## 7. Custom code (glue only)

Use a `custom` step only when no registered tool does the needed adaptation: `adapter` (load an unsupported format), `transform` (reshape/subset/convert artifact types), `summary` (a descriptive table from existing outputs), `figure`. Never implement an analysis method (clustering, models, tests). At most 2 attempts, 10 minutes each. Script API: `bioagent.custom_api` (`inputs`, `emit`, `metric`, `figure`).

## 8. Budget

The budget covers execution. Typical costs on ~10k cells / ~8k image-text pairs (GPU): QC, normalization, PCA, LSI, kNN, Leiden: seconds each; WNN ~1 min; `graph_compare` 1-3 min; scVI 2-4 min; `peak_gene_links` 1-3 min; UMAP ~30 s, t-SNE ~1 min, PaCMAP ~30 s, PHATE 1-2 min; `clip_encode` 1-2 min (cached afterwards); contrastive alignment 1-2 min; flows/VAEs on embeddings < 1 min. Keep 20 % of the budget in reserve for the revision round.
