import json
from pathlib import Path

import pytest

from davg.io import sha
from davg.kernels import REFERENCE_SHA
from davg.release import prepare
from davg.train import verify_foundation


ROOT = Path(__file__).resolve().parents[1]


def test_prepare_validates_release_and_existing_output(tmp_path):
    archive = ROOT / "releases/graz-grounded-vqa.zip"
    output = tmp_path / "dataset"
    release = prepare(archive, output, ROOT)
    assert release["total_qa"] == 11854
    assert release["raw_replay"]["split_sha256"] == release["files"]
    assert prepare(archive, output, ROOT) == release
    damaged = tmp_path / "broken.zip"
    damaged.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="archive checksum"):
        prepare(damaged, output, ROOT)
    (output / "train.jsonl").write_text("corrupt")
    with pytest.raises(ValueError, match="train.jsonl"):
        prepare(archive, output, ROOT)


@pytest.mark.parametrize("smoke", [True, False])
def test_foundation_is_bound_to_mode_weights_and_dataset(tmp_path, smoke):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    paths = {name: tmp_path / name for name in ("A1", "DirectF2")}
    for name, path in paths.items():
        path.write_text(name)
    checks = {name: sha(path) for name, path in paths.items()}
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({
        "checkpoints": {name: {"sha256": value} for name, value in checks.items()},
        "protocol": {"kind": "main_study_foundation", "kernel": REFERENCE_SHA, "cap": 0,
                     "smoke": smoke, "dataset_sha256": sha(manifest)}
    }))
    config = {"mode": "smoke" if smoke else "main", "initialization": "fresh_foundation",
              "foundation_receipt_sha256": sha(receipt), "anchor_sha256": checks, "training_cap_per_finding": 0}
    verify_foundation(config, receipt, tmp_path, paths, smoke)
    with pytest.raises(ValueError):
        verify_foundation(config, receipt, tmp_path, paths, not smoke)
    forged = dict(config, mode="main" if smoke else "smoke")
    with pytest.raises(ValueError, match="protocol"):
        verify_foundation(forged, receipt, tmp_path, paths, not smoke)
    paths["A1"].write_text("different weights")
    with pytest.raises(ValueError, match="checkpoint checksum"):
        verify_foundation(config, receipt, tmp_path, paths, smoke)

