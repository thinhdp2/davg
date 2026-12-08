# DA-VG: Domain-Enhanced Asymmetric Visual Grounding for Pediatric Wrist Radiographs

This is the official repository for the DA-VG manuscript. It contains the model implementation, the training and evaluation code, and the [Graz Grounded VQA dataset](releases/graz-grounded-vqa.zip).

## Overview

DA-VG addresses grounded visual question answering on pediatric wrist radiographs. Given a radiograph and a question, the model predicts an answer and a bounding box that localizes the evidence for it. DA-VG combines MedGemma and SKELEX features for question-conditioned localization, then pools MedGemma features from the predicted region into four evidence tokens for answer generation. [Method details](docs/METHOD.md)

## Installation

The code requires Python 3.11 or later. Install the CPU dependencies for data preparation.

```bash
git clone https://github.com/thinhdp2/davg.git
cd davg
python -m pip install -r requirements/cpu.txt -e .
```

The training notebook installs the pinned GPU dependencies. Use a CUDA runtime with native BF16 support, such as an NVIDIA L4 or A100. The MedGemma checkpoint requires access through Hugging Face. Grant the notebook access to a read token stored as the Colab secret `HF_TOKEN`. [Pretrained model revisions and terms](docs/THIRD_PARTY_NOTICES.md)

## Data Preparation

**Graz Grounded VQA** contains 11,854 annotation-derived question–answer pairs from GRAZPEDWRI-DX. L1 questions refer to a grid cell. L2 questions refer to a region relative to an anchor finding. The release contains ground-truth regions and fixed patient-level splits. [Dataset audit](docs/dataset_audit_report.md)

| Split | L1 | L2 | Total |
| --- | ---: | ---: | ---: |
| Training | 8,429 | 413 | 8,842 |
| Validation | 1,461 | 70 | 1,531 |
| Test | 1,392 | 89 | 1,481 |

Obtain the source radiographs and annotations from GRAZPEDWRI-DX. On Colab, set `GIT_URL` to `https://github.com/thinhdp2/davg.git` and `GIT_COMMIT` to the same full commit SHA in both notebooks. Run the dataset notebook with its default settings to verify and extract the QA release. Store the original `archive.zip` at `/content/drive/MyDrive/QViewBone/GRAZPEDWRI-DX/archive.zip` for reconstruction and training. [GRAZPEDWRI-DX data](https://doi.org/10.6084/m9.figshare.14825193.v2) · [Dataset notebook](notebooks/01_build_dataset.ipynb)

Use the release ZIP to prepare the dataset locally.

```bash
python -m davg.release prepare --archive releases/graz-grounded-vqa.zip --out datasets/graz-grounded-vqa
```

Use the source archive to regenerate the dataset from the original annotations.

```bash
python -m davg.release rebuild --archive /path/to/archive.zip --out datasets/rebuilt --receipt outputs/raw-replay.json
```

Reconstruction reproduced the exact SHA-256 hashes of all three QA splits. [Reconstruction record](docs/raw-replay.json)

## Training

Run the training notebook after preparing the QA release. It uses the full training split and selects checkpoints on the full validation split. Training starts with DirectF2 and A1 initialized from pretrained weights, then fits the grounding head and final fusion components. [Training notebook](notebooks/02_train_davg.ipynb) · [Training configuration](configs/main.json) · [Experiment protocol](docs/EXPERIMENTS.md)

Use the ablation notebook for the CPU analyses, fusion ablations, and evidence token experiments after training. It uses the frozen checkpoints and writes results to a separate run. [Ablation notebook](notebooks/03_run_ablations.ipynb) · [Experiment inventory](EXPERIMENT_INVENTORY.md)

Use the throughput benchmark to compare sequential and concurrent fusion training on one L4 at the same effective batch size. It reports throughput, device memory and paired validation results in a separate run. [Training benchmark notebook](notebooks/04_benchmark_training.ipynb)

The Qwen3-VL notebook uses the released QA and a separate backbone, cache and checkpoint lineage. Run its compatibility and training probes before selecting full training or evaluation. [Qwen3-VL notebook](notebooks/04_train_qwen3vl.ipynb) · [Backbone port and Colab stages](QWEN3VL_PORT.md)

The training configuration includes MedGemma-only grounding (G1), MedGemma with SKELEX (G4, DA-VG), and MedGemma with ImageNet MAE (G5). The three conditions share the foundation within a replication and use MedGemma for answer evidence.

The feature cache and its index are stored in `/content/davg-work/features/`. A new Colab runtime regenerates missing features from the source archive. Training writes `last.pt` and `best.pt` to `MyDrive/QViewBone/GRAZPEDWRI-DX/runs/main/<run_name>/`. Logs and results also appear under `/content/davg-work/runs/main/<run_name>/`. To resume an interrupted run, keep the same `RUN_NAME`, `GIT_COMMIT` and configuration. Training restores optimizer state and progress from the latest saved `last.pt`. [Reproducibility guide](docs/REPRODUCIBILITY.md)

## Evaluation

Use the same run name to evaluate the trained checkpoints under the fixed protocol. Set `FIT_FOUNDATION = False` and `FIT_MODEL = False`, then enable `EVALUATE_TEST` to evaluate the saved checkpoints on the held-out test split.

Generate the summary from the evaluated run's `fit` directory.

```bash
python -m davg.metrics --run /path/to/run/fit
```

The report includes answer accuracy, macro-F1, mean intersection over union (IoU), recall at IoU 0.5, and joint answer and localization accuracy at IoU 0.5. It uses paired bootstrapping at the patient level for comparisons. End-to-end GPU verification is pending.

## Citation

When using DA-VG or Graz Grounded VQA, reference this repository and include the Git commit and dataset version. Cite the original GRAZPEDWRI-DX paper for the source radiographs and annotations. [DA-VG repository](https://github.com/thinhdp2/davg) · [GRAZPEDWRI-DX paper](https://doi.org/10.1038/s41597-022-01328-z)

```bibtex
@article{nagy2022grazpedwri,
  title   = {A pediatric wrist trauma X-ray dataset ({GRAZPEDWRI-DX}) for machine learning},
  author  = {Nagy, Eszter and Janisch, Michael and Hržić, Franko and Sorantin, Erich and Tschauner, Sebastian},
  journal = {Scientific Data},
  year    = {2022},
  volume  = {9},
  pages   = {222},
  doi     = {10.1038/s41597-022-01328-z}
}
```

See the upstream terms for the source data and pretrained models. [Third-party notices](docs/THIRD_PARTY_NOTICES.md)
