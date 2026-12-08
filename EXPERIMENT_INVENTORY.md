# DA-VG Ablation Experiments

Open [03_run_ablations.ipynb](notebooks/03_run_ablations.ipynb) with the existing Drive dataset and `runs/main/replication-01`. For GPU stages, keep the original `archive.zip` in the project folder on Drive. The notebook includes the ablation code and verifies its hashes and the clean, pinned training checkout. The main experiment and intervention inputs are read-only.

Colab writes temporary data, feature tensors, the cache index, and working results under `/content/davg-work`. The notebook syncs durable results and logs to `runs/ablation/<run-name>` on Drive and restores them at startup. The trainer writes `fusion/last.pt` and `fusion/best.pt` directly to that Drive directory. It saves optimizer progress every 32 updates and at each completed epoch. Keep the run name and matching implementation to resume or skip verified stages. Select a new run name for a changed protocol or implementation and use one session per run.

The GPU workflow can restore the shared `feature_cache/davg-features.zip` from Drive before preflight and back it up after evaluation. Backup includes indexed feature tensors and their inventories. Restore copies and verifies the ZIP on the local disk and fills missing grids while preserving existing files. The feature pipeline still verifies the local grids and extracts missing features. The original PNG staging files and downloaded model weights remain in their own caches.

## What can run

| Research question | Experiment | Current coverage |
| --- | --- | --- |
| Patient split integrity and model lineage | EXP-01 | Release checksums, split separation, frozen rosters, recorded revisions and available weight hashes |
| Template and geometric shortcuts | EXP-02 | CPU text/fixed-grid controls. Feature perturbations and matched L1 training remain pending. |
| Encoder asymmetry | EXP-03 | R1, R3 and R4 fusion-only training. R0 and R2 read sealed G1 and G4 results. |
| Evidence token design | EXP-04 | T1, T2, T4 and T5 fusion-only training. T3 reads sealed G4 results. |
| Quadrant mass | EXP-05 | M1 and M2 fusion-only training. M0 reads sealed G4 results. |
| Global and local evidence | EXP-06 | Independent global-only, regional-only and pixel-space controls remain pending. The original evidence intervention stays separate. |
| Minority classes and Predicted–Mean | EXP-07 | Per-class metrics, IoU bins, per-QA paired disagreements and Oracle recovery fields from sealed evidence intervention results. |
| Box decoder | EXP-08 | Ground-truth-distribution decoder diagnostic. Validation quantile selection and the corresponding test run remain pending. |
| Paraphrases | EXP-09 | Requires a manually approved meaning-preserving paraphrase roster. |
| Independent and published baselines | EXP-10 | Requires dedicated training implementations and verified upstream protocols. |
| Independent challenge | EXP-11 | Requires a validated independent cohort. Current ablations use the official test split. |
| Inference and training efficiency | EXP-12 | ETRA-04 measures synchronized inference and reports available training times and parameter counts. |

The Role Routing comparison uses a shared adapter and four evidence tokens. Dual-source arms average the projected outputs from the two encoders.

## Hypotheses and evidence

| Hypothesis | Main evidence | Outstanding work |
| --- | --- | --- |
| H1 · Domain-enhanced grounding | G1, G4 and G5 | The comparison estimates effects of the complete encoders. |
| H2 · Question-conditioned localization | Spatial controls and region switching | Matched L1-only grid refinement, feature intervention and paraphrases |
| H3 · Grounding-to-answering | Predicted, Oracle and None; Joint@50 and IoU–answer analysis | Independent image-only VLM and matched grid-based evidence |
| H4 · Regional evidence utilization | Main Study region-level Predicted, Oracle, Wrong, Random, Mean and None | Global and regional decomposition and content controls |
| H5 · Asymmetric role routing | R0/G1 and R2/G4; runnable R1 and R3 | Evaluate R1/R3. R4 is the separate SKELEX-only regional extension EXT-08. |

## Evidence Token Representation Ablation

| ID | Notebook entry point | Comparison |
| --- | --- | --- |
| ETRA-01 | `ETRA_STAGES = ("etra01_smoke", "etra01")` | Original, Shuffle, Drop and Replace on the final embeddings of the same frozen G4. |
| ETRA-02 | Train and evaluate T2; read T3 | Four repeated pooled tokens against four distinct spatial tokens. |
| ETRA-03 | Train and evaluate K1, K9 and K16; read K4 | K1 = T1, K4 = T3, K9 = T4 and K16 = T5. |
| ETRA-04 | `ETRA_STAGES = ("benchmark",)` | Benchmark the four token counts using the same device, decoding settings and QA roster. |
| ETRA-05 | Unverified definition | Reserved. |

ETRA-01 intervenes at the token level after native F2 and contextual projection. The edits are deterministic per QA. Shuffle uses a nonidentity permutation, Drop physically retains two positions in their original order and Replace substitutes the mean of the three other original tokens into one position. The selected indices are exported per QA. Original must reproduce the sealed Main Study answers and boxes before full-split contrasts are accepted. ETRA-01 and the H4 region-level intervention use distinct run folders.

ETRA-04 measures grounding and answer inference from cached image features on 32 L1 and 32 L2 questions per repeat, with two warmup batches and three measured repeats. It excludes model loading and feature extraction and reports quality from the full official test split. A blank training time indicates that the source fit receipt lacks that value. Benchmarks and matched ETRA-01 predictions are exported under `etra04_efficiency/` and `etra01_token_intervention/`.

## Core protocol

R1 uses the G1 head. R3, R4, T1, T2, T4, T5, M1 and M2 use the G4 head. All heads, encoders and the answer backbone are frozen. The readouts start from the same Main Study DirectF2 projection and A1 context adapter as their Main Study references. The MedGemma global image remains active. SKELEX maps are aligned to the MedGemma grid by area overlap; when the feature widths differ, a fixed adaptive channel average maps SKELEX to the shared projection width. Dual-source arms average the projected MedGemma and SKELEX outputs. Parameter counts are shared across role conditions. A specialist vector enters an adapter initialized on MedGemma features, so the results are conditional on that shared initialization and channel mapping.

T1 uses one attention-pooled vector. T2 repeats that vector four times. T4 uses a 3 × 3 partition with boundaries at the centroid ± 1/6 along each axis, in native normalized coordinates. T5 uses a 4 × 4 partition with boundaries at the centroid − 1/4, centroid, and centroid + 1/4 along each axis. Empty regions fall back to the global attention-weighted vector. T3 retains the original Main Study quadrant rule. Comparisons across K4, K9 and K16 change both spatial partition and token count.

M1 multiplies the combined projected token and context residual by four times the quadrant mass. A quadrant of zero mass contributes zero. M2 adds a zero-initialized, bias-free linear embedding of the centered quadrant mass to the original token. M2 adds one parameter per answer embedding channel.

Fusion uses the main experiment's training and validation rosters, optimizer, effective batch and checkpoint selection. A test evaluation must pass per-QA attention, layout, point and box parity against the sealed reference. Smoke writes to an isolated directory and generates answers on validation only. The report matches QA and uses patient-cluster bootstrap intervals for accuracy, Macro-F1 and localization outcomes. A bootstrap draw computes Macro-F1 over labels with true support in that draw.

## Provenance and execution status

Main Study checkpoints identify pinned model revisions. The upstream SKELEX repo publishes the radiograph foundation checkpoint, and the paper describes GRAZPEDWRI-DX as downstream fine-tuning. Public documentation cannot establish per-image independence from every pretraining corpus. [SKELEX official checkpoint](https://huggingface.co/skhoha/SKELEX) · [SKELEX paper](https://www.nature.com/articles/s41746-026-02826-9) · [MedGemma model card](https://huggingface.co/google/medgemma-1.5-4b-it) · [ViT-MAE model card](https://huggingface.co/facebook/vit-mae-large)

The available main experiment and evidence results can support CPU summaries. Inference and GPU training also require the checkpoint weights on Drive. Both `RUN_CPU` and `RUN_GPU` are enabled by default. Run all executes the CPU audit, trains and evaluates every core arm, then runs the token intervention, efficiency benchmark, and summary. Result ZIPs appear in `exports/` on Drive and Colab requests a download after each configuration and for the consolidated results. With `CONTINUE_ON_ERROR = True`, recoverable arm errors are logged and independent work continues. Shared input, checksum and parity failures stop the run. Set `EXPORT_CHECKPOINTS = True` to include weight files in the ZIPs.

Core GPU conditions require their own receipts before they can be reported as completed. Matched grid refinement, visual feature interventions, independent MedGemma LoRA, Global-F2, regional-only answering, crop- and mask-based evidence, validation quantile selection, paraphrase robustness, detector–VLM comparisons, and external baselines remain pending. ETRA-05 requires a confirmed definition.
