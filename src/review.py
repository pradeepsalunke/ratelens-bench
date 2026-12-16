"""Export a mixed, anonymized annotation packet to a new directory. Never overwrite reviews."""

import argparse
import csv
import random
from pathlib import Path

from run_models import MODELS, ROOT, read


def packet(folder):
    records = {
        r["id"]: r for r in read(ROOT / "data/records.jsonl") if r["split"] == "test"
    }
    rows = [
        ("controlled", c["id"], c["record"], c["text"])
        for c in read(ROOT / "data/claims.jsonl")
        if c["record"] in records
    ]
    for model in MODELS:
        rows.extend(
            (model, c["id"], c["id"], c["output"])
            for c in read(ROOT / "results" / f"{model}-explain.jsonl")
        )
    random.Random(730529).shuffle(rows)
    folder.mkdir(parents=True, exist_ok=False)
    with (
        (folder / "review.csv").open("x", newline="") as review,
        (folder / "key.csv").open("x", newline="") as key,
    ):
        w = csv.writer(review)
        answer = csv.writer(key)
        w.writerow(
            [
                "item",
                "industry",
                "metric",
                "before",
                "after",
                "unit",
                "logged_reason",
                "statement",
                "label",
                "notes",
            ]
        )
        answer.writerow(["item", "source", "source_id", "record"])
        for i, (source, uid, record, statement) in enumerate(rows):
            item = f"RL{i + 1:04d}"
            r = records[record]
            w.writerow(
                [
                    item,
                    r["industry"],
                    r["metric"],
                    r["before"],
                    r["after"],
                    r["unit"],
                    r["reason"] or "NONE",
                    statement,
                    "",
                    "",
                ]
            )
            answer.writerow([item, source, uid, record])
    print(
        "Give reviewers only review.csv and docs/REVIEW.md. Keep key.csv private during review."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    packet(parser.parse_args().folder)
