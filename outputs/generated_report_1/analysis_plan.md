# Analysis plan: pbmc_multiome

**Objective:** Identify and characterize major PBMC populations, assess whether combining RNA and ATAC improves population recovery over either modality alone, link accessible regions to marker genes, and flag cells with unusual profiles or RNA-ATAC disagreement.

**Interpretation:** Primary deliverable: the major PBMC populations found without labels (structure_discovery/clustering) on the best representation. Secondary: (1) whether a joint RNA+ATAC graph recovers populations better than RNA-only or ATAC-only (integration/modality_fusion), judged label-free by graph_compare and audited against the reference labels; (2) characterization of the discovered populations by RNA markers, differential accessibility and prior-knowledge marker annotation (differential_characterization/group_markers); (3) cis peak-gene links for canonical PBMC marker genes (cross_modal_relation/feature_association); (4) flagging unusual cells and cells whose RNA and ATAC views disagree (atypicality). Reference labels (cell_type) are used for audit only; they were produced on the RNA side (GLUE preprocessed RNA object), so label agreement is expected to favour RNA-driven representations.

Locked at 2026-11-30 20:22:31; budget 25 min.

## Goals

| goal | task | role | question | hypothesis |
|---|---|---|---|---|
| structure_discovery | clustering | primary | What major PBMC populations exist in this sample, found without reference labels? | Leiden on the selected graph recovers the major lineages (T, NK, B, monocytes, DCs) with reference ARI >= 0.5 |
| integration | modality_fusion | secondary | Does combining RNA and ATAC recover populations better than either modality alone? | A joint graph (WNN or concat) agrees with both modalities better than either single-modality graph and recovers reference populations at least as well as RNA-only, and clearly better than ATAC-only |
| differential_characterization | group_markers | secondary | What genes and accessible regions distinguish each discovered population, and which known cell types do they correspond to? | Each cluster has canonical PBMC marker genes; marker-panel annotation agrees with the reference at lineage level |
| cross_modal_relation | feature_association | secondary | Which accessible regions near canonical marker genes co-vary with the genes' expression? | Significant cis peak-gene correlations exceed an accessibility-matched trans null and are predominantly positive |
| atypicality | unusual_content | secondary | Which cells have unusual joint profiles, and which cells show RNA-ATAC disagreement? | A density scorer on the joint embedding detects synthetic off-manifold cells better than kNN distance; a cross-modal alignment detects swapped RNA/ATAC pairs well above chance |

## Response to detected challenges

| challenge | response | how |
|---|---|---|
| high_sparsity__rna | addressed | steps norm_rna (log-CP10k + 2000 HVGs) and pca_rna; markers and annotation use log-normalized counts |
| high_dimensional__rna | addressed | norm_rna selects 2000 HVGs and pca_rna reduces to 50 components before any graph, fusion or scorer |
| high_sparsity__atac | addressed | step lsi_atac (binarize + TF-IDF + LSI) instead of PCA on raw peak counts; peak_gene_links aggregates cells into metacells |
| high_dimensional__atac | addressed | lsi_atac keeps the top 50000 peaks and 50 LSI components |
| atac_depth_confound__atac | addressed | lsi_atac uses drop_first=auto so LSI component 1 (/r/ with depth = profile value) is dropped before graphs and fusion; dropped_comp1 is reported |
| class_imbalance | dismissed | no classification goal; labels are audit-only (ARI/NMI, lineage accuracy), which are not trained on the imbalanced classes |
| rare_classes | dismissed | no classifier is trained; HSPC and Plasma may merge into neighbouring clusters, which is reported as a limitation of the label audit |

## Assumptions

- Single donor/sample with no batch column: no batch harmonization; marker and differential-accessibility p-values are descriptive only
- Reference labels came from the RNA side (GLUE RNA h5ad), so label-based audits are biased toward RNA representations; method selection is label-free
- No questions allowed: canonical PBMC marker genes were chosen from prior knowledge for peak-gene linking

## Not attempted

| goal | reason |
|---|---|
| prediction_annotation/classification | not asked; supervised classification would only re-learn the RNA-derived reference labels |
| controlled_synthesis | not asked by the objective |
| integration/batch_harmonization | single batch (profile.n_batches = 1) |

## Steps

| step | tool | heritage | stage | inputs | params | serves | rationale |
|---|---|---|---|---|---|---|---|
| qc_rna | qc_metrics | new | qc | counts=data:rna | nmads=5 | atypicality/unusual_content | QC gate for RNA (library size, detected genes, MT fraction); its outlier score is related to atypicality scores to see whether 'unusual' just means low quality |
| qc_atac | qc_metrics | new | qc | counts=data:atac | nmads=5 | atypicality/unusual_content | QC gate for ATAC fragments-in-peaks depth; flags only, no cells removed |
| norm_rna | normalize_hvg | new | preprocess | counts=data:rna | n_hvg=2000, scale=yes | integration/modality_fusion, structure_discovery/clustering | RNA is 95% zeros over 36601 genes: log-normalize and keep HVGs before PCA |
| pca_rna | pca | dr | represent | matrix=norm_rna | n_comps=50 | integration/modality_fusion, structure_discovery/clustering | standard linear RNA embedding; RNA-only baseline representation |
| lsi_atac | tfidf_lsi | new | represent | counts=data:atac | n_peaks=50000, n_comps=50, drop_first=auto, drop_depth_r=0.9, scale_components=yes | integration/modality_fusion, structure_discovery/clustering | ATAC is 91% zeros and LSI-1 tracks depth (/r/ = 0.91): TF-IDF/LSI with automatic removal of the depth component |
| g_rna | knn_graph | new | cluster | embedding=pca_rna | k=15 | integration/modality_fusion | RNA-only graph: single-modality candidate and baseline |
| g_atac | knn_graph | new | cluster | embedding=lsi_atac | k=15 | integration/modality_fusion | ATAC-only graph: single-modality candidate |
| concat | concat_fusion | new | integrate | a=pca_rna, b=lsi_atac | n_comps=50 | integration/modality_fusion | simplest joint embedding (equal block variance, global weighting); also the embedding for scorers and UMAP because WNN yields only a graph |
| g_concat | knn_graph | new | cluster | embedding=concat | k=15 | integration/modality_fusion | graph of the concatenation fusion |
| wnn | wnn | new | integrate | a=pca_rna, b=lsi_atac | k=20, n_multineighbors=200, l2norm=yes | integration/modality_fusion | per-cell modality weighting (Hao et al. 2021): the standard joint graph for paired RNA+ATAC; its per-cell RNA weight is reported |
| mvae | mvae_fusion | mmrl | integrate | a=pca_rna, b=lsi_atac | d=20, epochs=150 | integration/modality_fusion | nonlinear product-of-experts challenger that keeps shared and modality-specific variation |
| g_mvae | knn_graph | new | cluster | embedding=mvae.embedding | k=15 | integration/modality_fusion | graph of the multimodal VAE latent |
| leiden_rna | leiden | new | cluster | graph=g_rna | resolution=1 | integration/modality_fusion | RNA-only clusters for the population-recovery audit |
| leiden_atac | leiden | new | cluster | graph=g_atac | resolution=1 | integration/modality_fusion | ATAC-only clusters for the population-recovery audit |
| leiden_concat | leiden | new | cluster | graph=g_concat | resolution=1 | integration/modality_fusion | concat-fusion clusters for the population-recovery audit |
| leiden_wnn | leiden | new | cluster | graph=wnn | resolution=1 | integration/modality_fusion | WNN clusters for the population-recovery audit |
| clusters | leiden | new | cluster | graph=select:joint | resolution=1 | structure_discovery/clustering | final populations on the graph selected label-free by graph_compare |
| audit_rna | label_audit | new | describe | labels=leiden_rna |  | integration/modality_fusion | reference agreement of RNA-only clusters (audit only) |
| audit_atac | label_audit | new | describe | labels=leiden_atac |  | integration/modality_fusion | reference agreement of ATAC-only clusters (audit only) |
| audit_concat | label_audit | new | describe | labels=leiden_concat |  | integration/modality_fusion | reference agreement of concat clusters (audit only) |
| audit_wnn | label_audit | new | describe | labels=leiden_wnn |  | integration/modality_fusion | reference agreement of WNN clusters (audit only) |
| audit_clusters | label_audit | new | describe | labels=clusters |  | structure_discovery/clustering | reference agreement of the final populations (audit only, never used for selection) |
| markers_rna | markers | new | test | counts=data:rna, labels=clusters | n_top=25 | differential_characterization/group_markers | one-vs-rest Wilcoxon RNA markers per population; descriptive p-values (single donor) |
| markers_atac | markers | new | test | counts=data:atac, labels=clusters | n_top=25, max_features=30000 | differential_characterization/group_markers | differentially accessible peaks per population on binarized ATAC |
| annot | marker_annotation | new | annotate | counts=data:rna, labels=clusters | panel=pbmc, min_margin=0.1 | differential_characterization/group_markers | names clusters from a PBMC marker panel without reference labels, abstaining when ambiguous |
| audit_annot | label_audit | new | describe | labels=annot |  | differential_characterization/group_markers | accuracy of panel annotation vs reference at exact and lineage level (audit only) |
| links | peak_gene_links | new | test | rna=data:rna, atac=data:atac, labels=clusters, embedding=concat | genes=CD14, LYZ, FCGR3A, MS4A7, MS4A1, CD79A, PAX5, CD3E, CD4, CD8A, IL7R, CCR7, LEF1, TCF7, SELL, FOXP3, GNLY, NKG7, KLRD1, PRF1, FCER1A, CLEC10A, LILRA4, IL3RA, CD34, MZB1, JCHAIN, TRDC, SLC4A10, CSF1R, SPI1, EBF1, TBX21, GATA3, CEBPA, IRF8, window=100000, metacell_size=50, n_null=1000, fdr=0.05 | cross_modal_relation/feature_association | objective asks to link accessible regions to marker genes: canonical PBMC markers and lineage TFs, correlated across metacells against a trans accessibility-matched null |
| atyp_knn | knn_score | new | score | embedding=concat, qc=qc_rna | k=10, stress_frac=0.05 | atypicality/unusual_content | model-free baseline scorer on the joint embedding |
| atyp_ppca | ppca_score | gen | score | embedding=concat, qc=qc_rna | n_components=10, stress_frac=0.05 | atypicality/unusual_content | linear Gaussian density challenger |
| atyp_flow | flow_score | gen | score | embedding=concat, qc=qc_rna | epochs=200, transforms=4, hidden=128, stress_frac=0.05 | atypicality/unusual_content | exact non-Gaussian density challenger; n = 7702 training cells is enough for a small flow |
| dcca | dcca | mmrl | integrate | a=pca_rna, b=lsi_atac | d=20, epochs=100 | atypicality/unusual_content | shared RNA-ATAC canonical space for cross-modal discordance (correlation-based) |
| clipf | clip_fusion | mmrl | integrate | a=pca_rna, b=lsi_atac | d=64, epochs=100, temperature=0.07 | atypicality/unusual_content | contrastive RNA-ATAC alignment, whose unit vectors suit cosine pair discordance |
| disc_dcca | pair_discordance | new | score | paired_embedding=dcca.paired_embedding | method=cosine, stress_frac=0.05 | atypicality/unusual_content | RNA-ATAC disagreement per cell in the DCCA space; stress test = swapped pairs |
| disc_clip | pair_discordance | new | score | paired_embedding=clipf.paired_embedding | method=cosine, stress_frac=0.05 | atypicality/unusual_content | RNA-ATAC disagreement per cell in the contrastive space |
| umap_joint | umap | dr | visualize | embedding=concat | n_neighbors=15, min_dist=0.1 | structure_discovery/clustering | 2-D picture of the joint embedding for figures only |
| fig_clusters | viz_plot | dr | describe | viz2d=umap_joint, color=clusters | title=Joint UMAP: discovered populations | structure_discovery/clustering | show discovered populations |
| fig_annot | viz_plot | dr | describe | viz2d=umap_joint, color=annot | title=Joint UMAP: marker-panel annotation | differential_characterization/group_markers | show cluster annotations |
| fig_atyp | viz_plot | dr | describe | viz2d=umap_joint, scores=select:atyp | title=Joint UMAP: atypicality score | atypicality/unusual_content | where unusual cells sit |
| fig_disc | viz_plot | dr | describe | viz2d=umap_joint, scores=select:disc | title=Joint UMAP: RNA-ATAC discordance | atypicality/unusual_content | where RNA-ATAC disagreement concentrates |

## Comparisons (selection rules)

| comparison | serves | candidates | baseline | evaluator | metrics | rule | rationale |
|---|---|---|---|---|---|---|---|
| joint | integration/modality_fusion | rna_only=g_rna, atac_only=g_atac, concat=g_concat, wnn=wnn, mvae=g_mvae | rna_only | graph_compare | stability_ari, balanced_agreement, heldout_modality_r2, marker_coherence | margin=0.02, min_wins=majority | label-free test of whether a joint graph beats the strongest single modality (RNA) on a common graph artifact; RNA-only is the baseline so a joint method is selected only if it wins a majority of metrics by the margin |
| atyp | atypicality/unusual_content | knn=atyp_knn, ppca=atyp_ppca, flow=atyp_flow | knn | step_metrics | stress_auroc | margin=0.02, min_wins=majority | scorers report a comparable synthetic stress AUROC; kNN distance is the model-free baseline |
| disc | atypicality/unusual_content | dcca=disc_dcca, clip=disc_clip | dcca | step_metrics | stress_auroc | margin=0.02, min_wins=majority | which cross-modal space best detects swapped RNA/ATAC pairs; DCCA (correlation-only) as the simpler baseline |

## Pre-registered criteria

| criterion | goal | key | op | target | weak band | description |
|---|---|---|---|---|---|---|
| populations_recovered | structure_discovery | audit_clusters.ari | >= | 0.5 | 0.1 | final populations agree with the reference cell types at ARI >= 0.5 (audit only) |
| joint_beats_atac | integration | audit_wnn.ari | > | key=audit_atac.ari, plus=0.02 | 0.02 | WNN clusters recover reference populations better than ATAC-only clusters |
| joint_vs_rna | integration | audit_wnn.ari | > | key=audit_rna.ari, plus=0.02 | 0.02 | WNN clusters recover reference populations better than RNA-only clusters (labels are RNA-derived, so this is a hard test) |
| joint_agreement | integration | cmp.joint.wnn.balanced_agreement | > | key=cmp.joint.rna_only.balanced_agreement, plus=0.02 | 0.02 | label-free: WNN neighbourhoods agree with both modalities better than RNA-only |
| annotation_lineage | differential_characterization | audit_annot.accuracy_lineage | >= | 0.8 | 0.1 | marker-panel annotation of clusters matches the reference lineage for >= 80% of cells |
| links_above_null | cross_modal_relation | links.median_r_sig | > | key=links.null_median_r, plus=0.05 | 0.05 | significant peak-gene correlations exceed the trans null |
| links_positive | cross_modal_relation | links.frac_positive_among_sig | >= | 0.7 | 0.1 | most significant links are positive (accessibility tracks expression) |
| atyp_detects | atypicality | atyp_flow.stress_auroc | > | key=atyp_knn.stress_auroc, plus=0.02 | 0.02 | flow density beats the kNN baseline at detecting synthetic off-manifold cells |
| discordance_detects | atypicality | disc_clip.stress_auroc | >= | 0.8 | 0.1 | contrastive RNA-ATAC space detects swapped pairs well above chance |
