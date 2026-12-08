# Qwen3-VL cross-backbone experiment

Use [04_train_qwen3vl.ipynb](notebooks/04_train_qwen3vl.ipynb) on an NVIDIA L4. Publish the new source files and notebook together, then set `REPO_REVISION` to that Git commit. For a project folder already on Drive, set `SOURCE_DIR` to that folder. The notebook also needs the original `archive.zip`, the prepared Graz Grounded VQA release and the sealed MedGemma reference under `runs/main/replication-01`. Qwen uses its public weights and can use an `HF_TOKEN` secret for encoder access.

## Execution

1. Start with `STAGES = ("preflight", "smoke", "benchmark")`. The driver checks the official rosters and existing reference protocol. Smoke uses validation QA. Benchmark uses train QA and records allocated and reserved memory, sampled GPU utilization, synchronized step time, throughput, CE deltas and gradient cosine similarity.
2. After both checks succeed, select `foundation`, `grounding`, `fusion` and `evaluate` to run the main study. `MAIN_ARMS` selects G1, G4 and G5. `EVALUATE_LORA` also scores the Qwen Foundation's V0 image-only LoRA control.
3. Select `evidence`, `ablation-fit`, `ablation-evaluate`, `etra`, `efficiency` and `report` as their dependencies become available. ETRA-04 uses the completed token configurations and the sealed G4 reference.
4. Reuse the run name, source and inputs for recovery. The notebook writes checkpoints, stage receipts and test results to `runs/qwen3vl/<run-name>/`. The ZIP is saved under `runs/qwen3vl/exports/`. Enable `DOWNLOAD_RESULTS` only for the manual download cell.

## Backbone mapping

| Component | Qwen implementation |
| --- | --- |
| Native vision | Official Qwen3-VL BF16 vision tower, dynamic aspect-preserving image processing, temporal grid one and native spatial merging. The final pre-merger features are reordered to a raster grid and area-coarsened to a maximum 32 cells per axis. |
| Global image and question | The native Qwen chat template supplies the image placeholder run and the question. Cached post-merger embeddings and every DeepStack layer re-enter the official model vision interface. Qwen computes multimodal RoPE from `image_grid_thw`, input IDs and the attention mask, including during generation. |
| Regional evidence | Existing area-overlap alignment, two-branch grounding, grounder supervision and decoder. F2 pools four regional vectors on the native grid and projects them to Qwen's language embedding width. They occupy ordinary text positions before the answer. |
| Foundation and LoRA | Original Foundation chain and optimization budgets run from newly initialized Qwen LoRA and evidence adapters. V0 supplies the image-only LoRA evaluation. A1 and DirectF2 initialize the main fusion and ablations. |
| G1, G4 and G5 | The native-only control activates both equal-capacity branches. G4 introduces SKELEX. G5 uses ImageNet MAE as the generic control. All use native Qwen evidence in the answer path. |
| H1–H5 and ETRA | The existing registry, implemented CPU diagnostics, regional cohorts, role-routing, token-count and mass-aware ablations, and ETRA-01–04 are reused. Review the registry for pending experiments such as matched grid refinement and ETRA-05. |
| Comparisons | Released test QA, original answer parser and metrics, paired patient-cluster contrasts within each backbone, and a separate side-by-side results table. LoRA has answer metrics. |

## Protocol decisions and limitations

- The visual pixel budget is capped at 262,144 pixels to bound Qwen's merged token count and the storage cost of DeepStack features. This is a backbone-specific input policy. The source PNGs, QA and normalized regions remain the same. For aspect ratios in the official data, the processor chooses the patch grid, so the token count can vary by image.
- The workflow keeps the source optimizer, epoch budget, seed, sampling, effective batch and checkpoint selection. The benchmark ranks the microbatch candidates but the primary comparison keeps the registered microbatch. The Qwen benchmark uses one sequential process. Independent concurrent Qwen fitting requires its own verification.
- Foundation and fusion preserve `last.pt` along with `best.pt`. The reference trainers reconstruct shuffling and RNG from the locked seed, epoch and optimizer-step offset. Grounding retains its original epoch-boundary recovery. The fixed-budget workflow uses no learning-rate scheduler.
- Qwen writes its own native and imported encoder cache. Matching shared SKELEX/MAE features are copied only after validating their original inventory and checksums. The notebook can back up and restore the Qwen cache as a separate ZIP under `feature_cache/qwen3vl/`. The cache contains frozen base image inputs and is separate from trainable answer or evidence states.
- GPU smoke, benchmark and final comparisons require the actual L4 run. The notebook writes the observed compatibility and benchmark results to `checks/smoke.json` and `checks/benchmark.json`. A full GPU stage requires both matching receipts. Full-training results and throughput conclusions remain pending until those runs complete.

## Verification performed

The CPU preflight passed against the original radiograph archive, the released split files and the sealed MedGemma reference. It rejected a modified split. The project test suite passed all nine tests with Transformers 4.57.1 installed. The Qwen integration test uses a small randomly initialized official Qwen3-VL model on CPU. It checks dynamic image grids, cached versus direct visual logits, answer masking, batch versus single-sample loss, fusion gradients, generation, ETRA token removal and fusion resume. Its results provide interface coverage. Full-model memory, throughput and training metrics require the L4 run.

The native model and software contract are pinned to the published Qwen revision and Transformers 4.57.1. [Qwen3-VL model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) · [Pinned Transformers implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)
