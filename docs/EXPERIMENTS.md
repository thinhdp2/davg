# Experimental protocol

The training entry point implements the shared fresh foundation and the G1, G4 and G5 comparison. G1 uses MedGemma grounding. G5 adds ImageNet MAE. G4 adds SKELEX. All three use MedGemma regional evidence and F2 fusion.

| Later milestone | Controlled comparison |
| --- | --- |
| Main comparisons | Majority and question-only controls, full-image MedGemma LoRA, Fixed Grid, Learned Spatial Prior, MedGemma Grid Refinement (B2) and Specialist Grid Refinement (B5). Train MedGemma LoRA as an independent baseline directly from MedGemma. |
| Spatial supervision | Fit a separate L1-only DA-VG comparator using the same grounding and fusion rosters as the grid baselines. The main DA-VG, G1 and G5 conditions use L1 and L2. |
| Role Routing | R0 uses G1, R1 adds specialist evidence to G1, R2 uses DA-VG and R3 adds specialist evidence to DA-VG. Preserve the shared adapter, equal mean and four evidence tokens. |

Before full training, select natural or class-aware training using validation, then freeze schedules, supervision, seeds, metric definitions and cohort membership. Report class support with Macro-F1, spatial and joint metrics, multi-question and paired-region measures. Quantify paired uncertainty by patient, accounting for repeated seeds. Export prompt-level predictions and cohort counts with each result.

## Evidence intervention

The Colab **Evaluate evidence interventions** cell runs inference with the frozen G4 grounding and fusion checkpoints. It verifies the saved fit protocol and the checkpoint hashes. Use the same checkout and GPU environment as the fitted run. For a checkout that predates this diagnostic, place `scripts/evaluate_evidence.py` in the project folder on Drive. The script uses the test split and shares the local feature cache with the standard evaluator.

| Condition | Evidence passed to answer generation |
| --- | --- |
| Predicted | The standard G4 attention and F2 transfer. |
| Oracle | The released target ROI, pooled through the trained F2 path. |
| Wrong | A different finding on the same image, disjoint from the target and any L2 anchor. Select the closest target area and break ties by annotation ID. Exclude the L2 anchor finding from the candidates. |
| Random | A seeded, uniformly proposed placement of a box with the target's width and height. Require separation from the target and any L2 anchor. Try up to 256 placements per QA. |
| Mean | The area-weighted whole-image MedGemma feature, repeated across the four evidence positions. |
| None | The same image and question with the F2 evidence positions removed. |

The paired report intersects eligible QA IDs for each contrast and reports accuracy, Macro-F1 and class support for both conditions. Accuracy differences use paired patient-cluster bootstrap intervals. Report the full eligible set, L1, L2, non-fracture, and the QA that participate in distinct-finding, distinct-ROI pairs on the same image. The non-fracture and multi-finding intersection is also reported. The injected box is a diagnostic input. Answer metrics do not score it as a model prediction. When the sealed standard evaluation is available, the report checks Predicted answer and box parity against it.

Results belong in `evidence_intervention/G4_42/` beside the `fit/` directory. The cohort manifest records per-condition eligibility and injected regions. Per-condition prediction seals allow a subsequent session to reuse completed conditions.
