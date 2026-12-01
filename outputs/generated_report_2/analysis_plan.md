# Analysis plan: roco

**Objective:** Evaluate image-caption correspondence, test whether lightweight alignment improves retrieval over frozen BiomedCLIP, characterize the main imaging/semantic groups, predict imaging modality from images alone, and rank potentially mismatched pairs.

**Interpretation:** Primary deliverable: how well ROCOv2 radiology images and captions correspond under frozen BiomedCLIP, and whether a lightweight alignment trained on the 6000 training pairs (closed-form CCA, residual contrastive heads) improves cross-modal retrieval over the frozen baseline (selection on validation, one final test evaluation). Secondary: (1) find the main groups among images from image-only embeddings and caption topics, (2) characterize those image groups by caption terms, (3) predict imaging modality from image embeddings only (captions name the modality in ~63% of cases, so text is excluded), (4) rank potentially mismatched image-caption pairs. Assumptions: BiomedCLIP is the encoder; reference modality labels are used only for the classification goal and for an audit of the clusters.

Locked at 2026-11-30 21:56:24; budget 25 min.

## Goals

| goal | task | role | question | hypothesis |
|---|---|---|---|---|
| cross_modal_relation | instance_retrieval | primary | How well do images and captions correspond, and does lightweight alignment on training pairs improve retrieval over frozen BiomedCLIP? | Frozen BiomedCLIP retrieves far above chance; a contrastive or CCA head fitted on ROCO training pairs adds a modest gain in validation mean R@10 (domain adaptation), although pretraining overlap may leave little room. |
| structure_discovery | clustering | secondary | What are the main imaging groups in image-only embedding space, and do they align with caption topics? | Image clusters largely follow imaging modality and body region, with moderate agreement with caption topics. |
| differential_characterization | topic_prevalence | secondary | Which caption terms distinguish each image cluster? | Each image cluster is enriched for modality and anatomy terms (e.g. CT/chest, MRI/brain, ultrasound). |
| prediction_annotation | classification | secondary | Can imaging modality be predicted from images alone, and does caption-aligned image space help? | A linear classifier on frozen image embeddings achieves high macro-F1, well above the majority baseline; rare PET is the weakest class. |
| atypicality | pair_discordance | secondary | Which image-caption pairs are most likely mismatched, and can the score detect synthetic caption swaps? | Cosine discordance detects swapped captions with high AUROC; top-ranked real pairs are generic, multi-panel or non-descriptive captions. |

## Response to detected challenges

| challenge | response | how |
|---|---|---|
| unstructured_modality__image | addressed | step enc (frozen BiomedCLIP image tower); all downstream analysis on embeddings |
| unstructured_modality__text | addressed | step enc (frozen BiomedCLIP text tower); topic_model/term_enrichment use raw text only for descriptive terms |
| class_imbalance | addressed | cls_cmp selects on validation macro-F1 and balanced accuracy; cls_final reports test macro-F1, balanced accuracy and per-class F1 (PET has 31 training images) |
| label_text_leakage | addressed | modality is predicted from image-only embeddings (enc.image, image views of aligned spaces); image clusters (cl_img) built on enc.image before term_enrichment |
| pretraining_overlap | addressed | near_duplicates audit (dups); conclusions rest on comparisons on the same encoder (cmp retr); absolute retrieval numbers reported as optimistic |
| paired_multimodal | addressed | comparison retr pits frozen pairs vs CCA vs contrastive heads; pair_discordance uses pairing as ground truth |
| single_batch | dismissed | no batch harmonization; enrichment z-scores are descriptive |
| reference_labels_available | addressed | labels used only in classification (cls_cmp, cls_final) and in audit (step audit) of image clusters |

## Assumptions

- BiomedCLIP is the encoder; ROCO pairs may overlap its pretraining, so absolute retrieval is optimistic
- Single source: enrichment statistics are descriptive
- Classifier candidates use image embeddings only at inference; aligned image views were trained with caption pairing but never with modality labels

## Not attempted

| goal | reason |
|---|---|
| integration | not asked; joint image-text representation not needed beyond retrieval alignment |
| controlled_synthesis | not asked |

## Steps

| step | tool | heritage | stage | inputs | params | serves | rationale |
|---|---|---|---|---|---|---|---|
| enc | clip_encode | mmrl | represent | images=data:image, texts=data:text | encoder=biomedclip | cross_modal_relation/instance_retrieval, structure_discovery/clustering, prediction_annotation/classification, atypicality/pair_discordance | Images and captions are raw unstructured data; encode with the frozen biomedical CLIP towers (baseline representation). |
| dups | near_duplicates | new | qc | embedding=enc.image, texts=data:text | threshold=0.95 | cross_modal_relation/instance_retrieval | Audit train/held-out leakage before trusting held-out retrieval and classification. |
| cca | cca_align | mmrl | align | paired_embedding=enc.paired_embedding | d=64, reg=0.1, power=1 | cross_modal_relation/instance_retrieval | Cheap linear alignment challenger fitted on 6000 training pairs. |
| ctr | contrastive_align | mmrl | align | paired_embedding=enc.paired_embedding | epochs=60, temperature=0.02, lr=0.0001, batch_size=256, hidden=512, weight_decay=0.01, patience=8 | cross_modal_relation/instance_retrieval | Lightweight residual InfoNCE heads starting at identity: the 'lightweight alignment' the objective asks to test against frozen BiomedCLIP. |
| rtest | retrieval_test | mmrl | describe | paired_embedding=select:retr |  | cross_modal_relation/instance_retrieval | One-time held-out test retrieval of the selected representation with shuffled-caption null and random reference. |
| disc_frozen | pair_discordance | new | score | paired_embedding=enc.paired_embedding | method=cosine, stress_frac=0.05 | atypicality/pair_discordance | Baseline mismatch score: 1 - cosine between frozen image and caption embeddings. |
| disc_cca | pair_discordance | new | score | paired_embedding=cca | method=cosine, stress_frac=0.05 | atypicality/pair_discordance | Mismatch score in the CCA-aligned space. |
| disc_ctr | pair_discordance | new | score | paired_embedding=ctr | method=cosine, stress_frac=0.05 | atypicality/pair_discordance | Mismatch score in the contrastively aligned space. |
| g_img | knn_graph | new | cluster | embedding=enc.image | k=15 | structure_discovery/clustering | Image-only graph so groups are not driven by caption words (label-text leakage). |
| cl_img | leiden | new | cluster | graph=g_img | resolution=0.5 | structure_discovery/clustering, differential_characterization/topic_prevalence | Coarse resolution to recover main imaging groups rather than fine sub-clusters. |
| topics | topic_model | new | describe | texts=data:text | n_topics=8, min_df=3 | structure_discovery/clustering | Caption semantic themes as an independent text-side grouping. |
| agree | cluster_topic_agreement | new | describe | a=cl_img, b=topics.labels |  | structure_discovery/clustering | Do image groups and caption topics coincide (label-free)? |
| enrich | term_enrichment | new | test | texts=data:text, labels=cl_img | top_n=10, prior_weight=0.1, min_df=3 | differential_characterization/topic_prevalence | Characterize image-only clusters by distinguishing caption terms (non-circular since clusters ignore text). |
| audit | label_audit | new | describe | labels=cl_img |  | structure_discovery/clustering | Report-only agreement of image clusters with curated modality labels. |
| umap_img | umap | dr | visualize | embedding=enc.image |  | structure_discovery/clustering | Figure of image embedding structure. |
| plot_img | viz_plot | dr | describe | viz2d=umap_img, color=cl_img | title=BiomedCLIP image embeddings, Leiden clusters | structure_discovery/clustering | Display clusters on the 2-D layout (display only). |
| v_cca | view | new | represent | paired_embedding=cca | which=a | prediction_annotation/classification | Image side of the CCA space: image-only at inference. |
| v_ctr | view | new | represent | paired_embedding=ctr | which=a | prediction_annotation/classification | Image side of the contrastive space: image-only at inference. |
| cls_final | classify | mmrl | predict | embedding=select:cls_cmp | model=logreg, exclude_classes_below=5, cv_folds=5 | prediction_annotation/classification | Final classifier on the selected image-only feature set; test macro-F1, balanced accuracy, per-class F1 vs majority baseline. |

## Comparisons (selection rules)

| comparison | serves | candidates | baseline | evaluator | metrics | rule | rationale |
|---|---|---|---|---|---|---|---|
| retr | cross_modal_relation/instance_retrieval | frozen=enc.paired_embedding, cca=cca, contrastive=ctr | frozen | retrieval_compare | mean_r10, i2t_r1, t2i_r1 | margin=0.02, min_wins=majority | Directly tests whether lightweight alignment beats frozen BiomedCLIP on validation retrieval; frozen kept on ties. |
| cls_cmp | prediction_annotation/classification | frozen_image=enc.image, cca_image=v_cca, contrastive_image=v_ctr | frozen_image | classify_compare | val_macro_f1, val_balanced_accuracy | margin=0.02, min_wins=majority | Same logistic regression on image-only feature sets; macro metrics because of class imbalance. |
| disc_cmp | atypicality/pair_discordance | frozen=disc_frozen, cca=disc_cca, contrastive=disc_ctr | frozen | step_metrics | stress_auroc | margin=0.02, min_wins=majority | Choose the space whose discordance score best detects synthetic caption swaps. |

## Pre-registered criteria

| criterion | goal | key | op | target | weak band | description |
|---|---|---|---|---|---|---|
| retrieval_above_chance | cross_modal_relation | rtest.mean_r10 | > | key=rtest.random_r10, plus=0.1 | 0.05 | Selected representation retrieves test pairs far above random |
| retrieval_above_null | cross_modal_relation | rtest.mean_r10 | > | key=rtest.null_mean_r10, plus=0.1 | 0.05 | Test retrieval exceeds the shuffled-caption null |
| alignment_beats_frozen | cross_modal_relation | cmp.retr.contrastive.mean_r10 | > | key=cmp.retr.frozen.mean_r10, plus=0.02 | 0.02 | Contrastive heads improve validation mean R@10 over frozen BiomedCLIP by at least 0.02 |
| clusters_track_modality | structure_discovery | audit.nmi | >= | 0.3 | 0.1 | Image-only clusters carry imaging-modality information (audit only) |
| clusters_terms | differential_characterization | enrich.median_terms_abs_z_gt3 | >= | 3 | 1 | Typical image cluster has at least 3 strongly enriched caption terms |
| modality_prediction | prediction_annotation | cls_final.test_macro_f1 | > | key=cls_final.majority_test_macro_f1, plus=0.4 | 0.1 | Image-only modality classifier far exceeds majority-class macro-F1 |
| modality_balanced | prediction_annotation | cls_final.test_balanced_accuracy | >= | 0.7 | 0.1 | Balanced accuracy across six modalities including rare PET |
| discordance_detects_swaps | atypicality | disc_frozen.stress_auroc | >= | 0.8 | 0.1 | Even the baseline discordance score detects swapped captions |

## Revision

2026-11-30 21:58:33: Execution error, not a results-driven change: comparison disc_cmp was declared with higher_is_better=true (boolean) but the runner requires a per-metric map; execute crashed in select_winner before any discordance selection. Same candidates, metric, baseline and rule; only the field format is corrected. (triggered by -; changed disc_cmp; added -; re-ran disc_cmp).
