"""Prepare the verified release or regenerate its QA from GRAZ annotations."""
import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from .dataset import validate
from .reference import archived_protocol as ap
from .reference.expansion import generate
from .io import lines, save_json, sha

SPLITS = ("train", "validation", "test")
FILES = ("manifest.json", *(f"{s}.jsonl" for s in SPLITS))


def metadata(root):
    return json.loads((root / "data/release-lock.json").read_text())


def verify(folder, root):
    lock = metadata(root)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest != lock:
        raise ValueError("Release manifest differs from the pinned repository copy")
    rows = []
    for split in SPLITS:
        name = f"{split}.jsonl"
        if sha(folder / name) != lock["files"][name]:
            raise ValueError(f"Checksum mismatch for {name}")
        group = lines(folder / name)
        if len(group) != lock["summary"][split]["qa"] or any(r["public"]["split"] != split for r in group):
            raise ValueError(f"Invalid roster for {split}")
        rows.extend(group)
    validate(rows, json.loads((root / "data/v1/patient_splits.json").read_text()))
    return manifest


def prepare(archive, output, root):
    expected = (root / "data/release-archive.sha256").read_text().split()[0]
    if sha(archive) != expected:
        raise ValueError("Release archive checksum mismatch")
    if output.exists():
        return verify(output, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        with ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(FILES):
                raise ValueError("Unexpected release archive contents")
            for name in FILES:
                (stage / name).write_bytes(z.read(name))
        manifest = verify(stage, root)
        stage.rename(output)
    return manifest


def rebuild(archive, output, root, cache):
    lock = metadata(root)
    frozen = root / "data/v1"
    for name, checksum in lock["v1_reference"].items():
        if sha(frozen / name) != checksum:
            raise ValueError(f"Frozen construction input changed: {name}")
    source = ap.TemplateArchive(archive, cache)
    try:
        catalog, problems = ap.probe06_catalog(source)
        if problems or len(catalog) != 13946 or len(source.rows) != 20327:
            raise ValueError(f"Unexpected source inventory: {len(catalog)} images with findings, {problems[:3]}")
        one, two, seeds = [lines(frozen / f"{n}.jsonl") for n in ("L1", "L2", "L2_seed")]
        patients = json.loads((frozen / "patient_splits.json").read_text())
        roster = {r["gold"]["patient_id"] for r in one if r["public"]["split"] == "test"}
        configs, _ = generate(catalog, one, two, seeds, patients, roster, vars(ap))
        built = {}
        for level, group in zip(("L1", "L2"), configs["D5"], strict=True):
            for r in group:
                p, g = r["public"], r["gold"]
                qid = p["qa_id"]
                if qid in built:
                    raise ValueError(f"Duplicate generated QA identifier: {qid}")
                pub = {k: p[k] for k in ("qa_id", "image_id", "split", "question")}
                pub.update(level=level, subset=p["subset"], evidence_task="question_conditioned_grounding")
                gold = {k: g[k] for k in ("qa_id", "image_id", "patient_id", "split", "answer_class", "answer_text",
                                           "image_size", "annotation_sha256", "annotation_member", "diagnosis_uncertain", "review_status")}
                gold.update(grid_row=g.get("grid_row"), grid_col=g.get("grid_col"), relation=g.get("relation"),
                            subset=pub["subset"], evidence=g["evidence"], level=level)
                if "anchor_evidence" in g:
                    gold["anchor_evidence"] = g["anchor_evidence"]
                image = catalog[pub["image_id"]]
                objects = {obj["annotation_id"]: obj for obj in image["objects"]}
                target = objects[gold["evidence"]["annotation_id"]]
                if (target["bbox"] != gold["evidence"]["bbox"] or target["answer"] != gold["answer_class"]
                        or image["annotation_sha256"] != gold["annotation_sha256"]):
                    raise ValueError(f"Target differs from raw annotation for {qid}")
                if level == "L2":
                    gold["grid_row"] = gold["grid_col"] = None
                    if "anchor_evidence" not in gold:
                        gold["anchor_evidence"] = objects[g["anchor_annotation_id"]]
                    anchor = gold["anchor_evidence"]
                    if objects[anchor["annotation_id"]]["bbox"] != anchor["bbox"]:
                        raise ValueError(f"Anchor differs from raw annotation for {qid}")
                built[qid] = {"public": pub, "gold": gold}
        receipt = {"archive_fingerprint": source.fingerprint, "csv_sha256": source.csv_sha256, "qa": len(built)}
    finally:
        source.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for split in SPLITS:
            with (stage / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as out:
                for historical in lines(root / f"data/provenance/{split}.jsonl"):
                    row = built.pop(historical["qa_id"])
                    row["provenance"] = historical["provenance"]
                    out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if built:
            raise ValueError(f"Unexpected regenerated identifiers: {list(built)[:5]}")
        save_json(stage / "manifest.json", lock)
        verify(stage, root)
        if output.exists():
            verify(output, root)
        else:
            stage.rename(output)
    return receipt | {"split_sha256": lock["files"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "rebuild"))
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--root", default=Path.cwd(), type=Path)
    p.add_argument("--cache", default=Path("cache/raw"), type=Path)
    p.add_argument("--receipt", type=Path)
    a = p.parse_args()
    if a.mode == "prepare":
        result = prepare(a.archive, a.out, a.root)["summary"]
    else:
        result = rebuild(a.archive, a.out, a.root, a.cache)
    if a.receipt:
        save_json(a.receipt, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
