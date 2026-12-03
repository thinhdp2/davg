# Reproducibility

The source snapshot is derived from the supplied v0.1.0 research package. The review identifies upstream commit `917ee638d01365689bbc540634b546d080e20286`. This working directory was populated from the source ZIP. For publication record the actual commit of this implementation.

## Initialization and checkpoints

Select `configs/smoke.json` for the bounded G4 run (grounding seed 42) or `configs/main.json` for the research configuration. Foundation training emits `foundation_receipt.json` and `training_config.json`. Training checks the run mode, dataset fingerprint, sampling cap and both checkpoint hashes. Each compatible arm uses the same foundation within its replication. Grounding seeds 42, 43 and 44 measure grounding-seed variation. Foundation and fusion use seed 42.

For smoke, the sampler takes up to eight records per question level from each of train and validation. The GPU run loads fresh DirectF2 and A1, fits grounding and fusion and reloads the selected checkpoints before validating two generated answers and bounding boxes. Rerun with the same source, inputs and Drive directories to exercise resume. Inspect the foundation and condition histories, peak GPU memory and predictions before accepting P3. Smoke evaluation is restricted to validation. Test is a separate stage for a locked full run.

## Features and parity

Feature preparation verifies native image dimensions and source annotations, then caches one tensor per image and encoder. The persistent index records model and revision, input archive fingerprint, transforms, grid geometry, software versions and per-image hashes. Matching entries are staged and reused. Training reads only images referenced by its stage. Allow local disk and Drive space for tensors, models, images and checkpoints. A full MedGemma cache alone can exceed 34 GB.

The English numerical kernel derives from archived SHA-256 `bc81eaa642e756ce9c6ed72d2e34870d74997557cf8c9b218bb8ae57c9a6ed8e`. Diagnostic text was translated. The loader checks the installed kernel digest. The native-attention patch uses the same MedGemma grid for the final F2 pooling. The grounding head has 838,529 parameters and the final fusion update has 3,429,504. GPU parity and smoke acceptance require an actual native BF16 CUDA run.

## Verification

Use the pinned CPU stack and install the PyTorch CPU build and pytest for the geometry and metric tests. Run `python -m pytest -q` from the project root. Use notebook 01 or the README commands for full reconstruction. Only metadata, QA and frozen historical roster files are packaged with the source. Supply the radiographs separately.
