# Experimental protocol

The current training entry point implements the shared fresh foundation and the G1, G4 and G5 comparison. G1 uses MedGemma grounding. G5 adds ImageNet MAE. G4 adds SKELEX. All three use MedGemma regional evidence and F2 fusion. Only the CPU validation has been executed for this release.

| Later milestone | Controlled comparison |
| --- | --- |
| Main comparisons | Majority and question-only controls, full-image MedGemma LoRA, Fixed Grid, Learned Spatial Prior, MedGemma Grid Refinement (B2) and Specialist Grid Refinement (B5). Train MedGemma LoRA as an independent baseline directly from MedGemma. |
| Spatial supervision | Fit a separate L1-only DA-VG comparator using the same grounding and fusion rosters as the grid baselines. The main DA-VG, G1 and G5 conditions use L1 and L2. |
| Role Routing | R0 uses G1, R1 adds specialist evidence to G1, R2 uses DA-VG and R3 adds specialist evidence to DA-VG. Preserve the shared adapter, equal mean and four evidence tokens. |
| Evidence intervention | Use the same fresh DA-VG checkpoint with predicted, oracle, wrong, random, mean and no regional evidence. Define deterministic eligible paired QA and report oracle as a diagnostic. |

Before full training, select natural or class-aware training using validation, then freeze schedules, supervision, seeds, metric definitions and cohort membership. Report class support with Macro-F1, spatial and joint metrics, multi-question and paired-region measures. Quantify paired uncertainty by patient, accounting for repeated seeds. Export prompt-level predictions and cohort counts with each result.
