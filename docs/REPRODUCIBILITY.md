# Reproducibility

The source snapshot is derived from the supplied v0.1.0 research package. The review identifies upstream commit `917ee638d01365689bbc540634b546d080e20286`. This working directory was populated from the source ZIP. For publication record the actual commit of this implementation.

## Initialization and checkpoints

The training notebook uses `configs/main.json` for training on the full training split and checkpoint selection on the full validation split. Foundation training emits `foundation_receipt.json` and `training_config.json`. Training checks the run mode, dataset fingerprint, sampling cap and both checkpoint hashes. Each compatible arm uses the same foundation within its replication. The manuscript and current notebook workflow select seed 42 for Foundation, grounding and fusion. The pinned Main Study configuration authenticates existing receipts.

Resume with the same pinned revision, configuration, inputs, and Drive run directory. Match the GPU model and dependency versions recorded in the protocol. The notebook compares the active configuration with the pinned Git revision and the saved run configuration before launching training. Resume with the relevant training flags enabled. Completed stages load `best.pt`. Interrupted stages restore the weights, AdamW state and progress from `last.pt`. The saved optimizer state includes learning rates and weight decay. The pipeline uses fixed learning rates and the optimizer setting of 0.01 for weight decay. Recovery starts at the last saved step or epoch boundary. Save the foundation and model checkpoints on Drive and mirror logs and results to the local runtime. Evaluate the held-out test split in a separate stage after the protocol and checkpoints are fixed.

## Features and parity

Feature preparation verifies native image dimensions and source annotations, then caches one tensor per image and encoder. The local index records model and revision, input archive fingerprint, transforms, grid geometry, software versions and per-image hashes. Stages reuse matching entries in the same runtime and regenerate missing features in a new runtime. Each stage reads the images referenced by its split. Allow local disk space for the feature tensors, models and staged images. A full MedGemma cache alone can exceed 34 GB.

The English numerical kernel derives from archived SHA-256 `bc81eaa642e756ce9c6ed72d2e34870d74997557cf8c9b218bb8ae57c9a6ed8e`. Diagnostic text was translated. The loader checks the installed kernel digest. The native-attention patch uses the same MedGemma grid for the final F2 pooling. The grounding head has 838,529 parameters and the final fusion update has 3,429,504. GPU parity verification requires a native BF16 CUDA run.

## Verification

Use the pinned CPU stack and install the PyTorch CPU build and pytest for the geometry and metric tests. Run `python -m pytest -q` from the project root. Use notebook 01 or the README commands for full reconstruction. Only metadata, QA and frozen historical roster files are packaged with the source. Supply the radiographs separately.
