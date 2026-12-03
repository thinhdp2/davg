# DA-VG Main Study

This repository trains Domain-Enhanced Asymmetric Visual Grounding (DA-VG) on Graz Grounded VQA. G4 uses MedGemma and SKELEX for grounding. Four regional evidence tokens from MedGemma feed the F2 answer decoder. The Main Study fits its own DirectF2 and contextual A1 foundation from pretrained weights.

## Start on Colab

1. Place the project files (including `data/`, `releases/`, `requirements/` and `src/`) in `MyDrive/DA-VG/davg-research/`. After publishing the source, both notebooks also accept a Git URL and a full commit SHA.
2. Open [01_build_dataset.ipynb](notebooks/01_build_dataset.ipynb) in a CPU runtime. The default mode verifies and prepares the bundled release. For raw reconstruction, place the original GRAZ outer archive at `MyDrive/DA-VG/inputs/archive.zip` and select `rebuild`.
3. Open [02_train_davg.ipynb](notebooks/02_train_davg.ipynb) in a fresh native BF16 GPU runtime. Supply the same original archive, access to the pinned MedGemma model and a read token in the Colab secret `HF_TOKEN`. The default smoke run trains fresh foundation, grounding and fusion checkpoints, restores the selected weights and generates validation predictions.
4. Inspect `MyDrive/DA-VG/runs/smoke/replication-01/fit/conditions/G4_42/`. The outputs include the fit receipt, validation predictions and GPU memory use. Preserve the run directory to resume the same protocol.

## Run the data pipeline locally

From the repository root, use Python 3.11 or later. Install the pinned CPU dependencies and the package.

```sh
python -m pip install -r requirements/cpu.txt -e .
python -m davg.release prepare --archive releases/graz-grounded-vqa.zip --out datasets/graz-grounded-vqa
python -m davg.release rebuild --archive /path/to/archive.zip --out datasets/rebuilt --receipt outputs/raw-replay.json
```

## Research artifacts

- The [release ZIP](releases/graz-grounded-vqa.zip) contains 8,842 training, 1,531 validation and 1,481 test QA. The [raw replay receipt](docs/raw-replay.json) records matching hashes for all three reconstructed splits.
- [Reproducibility](docs/REPRODUCIBILITY.md) describes checkpoint identity, the feature cache, validation and held-out evaluation.
- [Experiments](docs/EXPERIMENTS.md) distinguishes available training commands from the remaining Main Study comparisons.
- [Dataset audit](docs/dataset_audit_report.md) explains the frozen construction inputs and historical cohort use. [Third-party notices](docs/THIRD_PARTY_NOTICES.md) list source credits and model terms.

CPU verification covers reconstruction, spatial geometry, metrics and release integrity. The end-to-end GPU verification is pending. The full-study results and publication tables depend on that run and the subsequent protocol freeze.
