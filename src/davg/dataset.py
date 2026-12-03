"""Validate the frozen QA roster and its patient-level split assignments."""
from collections import defaultdict

from .reference import archived_protocol as ap


def validate(rows, split_map):
    seen_ids = set()
    questions = set()
    patients = defaultdict(set)
    for row in rows:
        public, gold = row["public"], row["gold"]
        key = (public["image_id"], " ".join(public["question"].lower().split()))
        if public["qa_id"] in seen_ids or key in questions:
            raise ValueError("Duplicate QA")
        seen_ids.add(public["qa_id"])
        questions.add(key)
        for field in ("qa_id", "image_id", "split"):
            if public[field] != gold[field]:
                raise ValueError(f"Public and gold records disagree on {field}")
        patient = gold["patient_id"]
        if patient != str(int(public["image_id"].split("_")[0])):
            raise ValueError("Patient mismatch")
        if split_map[patient] != public["split"]:
            raise ValueError("Patient split changed")
        if not ap.valid_box(gold["evidence"]["bbox"]):
            raise ValueError("Invalid target box")
        if "anchor_evidence" in gold and not ap.valid_box(gold["anchor_evidence"]["bbox"]):
            raise ValueError("Invalid anchor box")
        if gold["answer_class"] not in ap.G2_NAMES:
            raise ValueError("Unknown finding")
        patients[public["split"]].add(patient)
    if any(patients[a] & patients[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Patient overlap")


if __name__ == "__main__":
    from .release import main
    main()

