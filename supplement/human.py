"""Offline record-level double annotation. No real reviewers' data in this repository."""

import collections
import json
import random
import sys
from pathlib import Path

from analyze import BASE, HERE, csvrows, index, rows

LABELS = "SNUBR"
FLAGS = "yes no unsure".split()


def sample():
    rng = random.Random(609641)
    gold = index(rows(BASE / "data/labels.jsonl"))
    claims = index(rows(BASE / "data/claims.jsonl"))
    records = index(rows(BASE / "data/records.jsonl"))
    candidates = collections.defaultdict(list)
    for uid, c in claims.items():
        i = c["record"]
        if records[i]["split"] == "test":
            candidates[gold[uid]["edit"]].append((i, c["text"], uid))
    for m in ("qwen", "smol", "qwen30"):
        p = (HERE if m == "qwen30" else BASE / "results") / (m + "-explain.jsonl")
        for r in rows(p):
            candidates[m].append((r["id"], r["output"], r["id"]))
    used = set()
    out = []
    for src in [
        "clean",
        "amount",
        "direction",
        "different_reason",
        "unsupported",
        "reversal",
        "qwen",
        "smol",
        "qwen30",
    ]:
        group = candidates[src].copy()
        rng.shuffle(group)
        j = 0
        for i, text, uid in group:
            if i in used:
                continue
            used.add(i)
            r = records[i]
            public = {
                k: r[k]
                for k in ("industry", "metric", "before", "after", "unit", "reason")
            }
            out.append((src, uid, dict(**public, text=text)))
            j += 1
            if j == 10:
                break
        assert j == 10
    assert len(used) == 90
    return out


def blinded(side):
    items = sample()
    rng = random.Random(7543 if side == "A" else 9821)
    rng.shuffle(items)
    return {f"{side}{j:03}": record for j, record in enumerate(items, 1)}


def make(folder):
    folder.mkdir(exist_ok=False, parents=True)
    template = (HERE / "review-template.html").read_text()
    for side in "AB":
        public = {k: v[2] for k, v in blinded(side).items()}
        js = json.dumps(public).replace("<", "\\u003c")
        (folder / f"Reviewer-{side}.html").write_text(
            template.replace("@@TASK@@", js).replace("@@SIDE@@", side)
        )
    print("Share one HTML file per reviewer. Keep both completed CSVs private.")


def parse(path, side):
    key = blinded(side)
    results = csvrows(path)
    assert len(results) == 90 and {x["item"] for x in results} == set(key), (
        "Expected all 90 distinct items for reviewer " + side
    )
    ans = {}
    for r in results:
        src, i, _ = key[r["item"]]
        lab = r["label"].upper().strip()
        flag = r["format_issue"].lower().strip()
        assert lab in set(LABELS) and flag in FLAGS, "Check " + r["item"]
        ans[src, i] = (lab, flag)
    return ans


def agree(pairs):
    n = len(pairs)
    assert n
    x = collections.Counter(a for a, b in pairs)
    y = collections.Counter(b for a, b in pairs)
    match = sum(a == b for a, b in pairs)
    p = sum(x[k] * y[k] for k in x) / (n * n)
    kappa = None if p == 1 else (match / n - p) / (1 - p)
    return dict(n=n, matches=match, agreement=match / n, kappa=kappa)


def report(a, b):
    assert set(a) == set(b)
    output = {}
    for scope in ["all", "controlled", "generated"]:
        keys = [
            key
            for key in a
            if scope == "all"
            or (key[0] in ("qwen", "smol", "qwen30")) == (scope == "generated")
        ]
        output[scope] = {}
        for j, axis in enumerate(["factual_label", "presentation_flag"]):
            pairs = [(a[k][j], b[k][j]) for k in keys]
            output[scope][axis] = agree(pairs)
            if j == 0:
                output[scope]["confusion_A_rows_B_cols"] = {
                    s: {t: pairs.count((s, t)) for t in LABELS} for s in LABELS
                }
    return output


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "make":
        make(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "score":
        print(
            json.dumps(
                report(parse(sys.argv[2], "A"), parse(sys.argv[3], "B")), indent=2
            )
        )
    else:
        sys.exit("Use human.py make NEW_DIRECTORY or human.py score A.csv B.csv")
