"""Recompute all scores without inference or external dependencies. Python 3.9+."""

import collections
import csv
import hashlib
import re
from decimal import ROUND_HALF_UP, Decimal

from run_models import MODELS, ROOT, jobs, read
from verify import extraction, grammar, judge, verdict

OUT = ROOT / "results"


def indexed(path):
    seq = read(path)
    out = {x["id"]: x for x in seq}
    assert len(seq) == len(out)
    return out


def export(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def inference(model, role):
    res = indexed(OUT / f"{model}-{role}.jsonl")
    tasks = dict(jobs("judge" if role == "choice" else role))
    assert set(res) == set(tasks), (model, role, len(res), len(tasks))
    assert all(
        x["prompt_sha256"] == hashlib.sha256(tasks[i].encode()).hexdigest()
        for i, x in res.items()
    )
    return {key: row["output"] for key, row in res.items()}


def assess_generation(r, text):
    """Post-run surface audit independent of the verifier's amount and reason parser."""
    s = text.strip().lower().rstrip(".").replace(",", "")
    m = re.fullmatch(
        r"(.+?) (rose|fell) by (\$?)(-?\d+(?:\.\d+)?)\s*(%|percentage points?|points|pp|dollars|usd|orders|count)?(?: because of (.+))?",
        s,
    )
    if not m:
        return dict(
            unparsed=1,
            direction_error="",
            magnitude_error="",
            unit_error="",
            unit_omitted="",
            reason_copy_error="",
            invented_when_blank="",
            metric_error="",
            value_error="",
            any_error="",
        )
    name, verb, prefix, num, suffix, why = m.groups()
    name = re.sub(
        r"^(?:the )?(?:(?:hotel|retail|finance|transport|transportation) )?", "", name
    )
    name = {"room rates": "room rate", "occupancy": "forecast occupancy"}.get(
        name, name
    )
    reason = re.sub(r"^(a|an|the) ", "", why or "")
    if reason in ("none", "no logged reason"):
        reason = ""
    if reason == "confirmed convention":
        reason = "convention confirmed"
    if reason in (
        "addition of group bookings",
        "addition of group booking",
        "addition of a group booking",
    ):
        reason = "group booking added"
    log = (r["reason"] or "").lower()
    before, after = Decimal(r["before"]), Decimal(r["after"])
    expected = abs(after - before)
    if r["unit"] == "percent":
        expected = (expected * 100 / before).quantize(
            Decimal(".01"), rounding=ROUND_HALF_UP
        )
    actual = (
        "USD"
        if prefix == "$" or suffix in ("usd", "dollars")
        else "percent"
        if suffix == "%"
        else "pp"
        if suffix in ("percentage points", "percentage point", "points", "pp")
        else "count"
    )
    omitted = actual == "count" and suffix is None and r["unit"] == "USD"
    errors = [
        (verb == "rose") != (after > before),
        Decimal(num) != expected,
        actual != r["unit"],
        omitted,
        reason != log,
        not log and bool(reason),
        name != r["metric"].lower(),
    ]
    return dict(
        zip(
            (
                "unparsed",
                "direction_error",
                "magnitude_error",
                "unit_error",
                "unit_omitted",
                "reason_copy_error",
                "invented_when_blank",
                "metric_error",
                "value_error",
                "any_error",
            ),
            map(int, [False, *errors, any(errors[:2]), any(errors)]),
        )
    )


def summary(rows):
    def count(pred):
        return sum(pred(x) for x in rows)

    cols = [
        "unparsed",
        "direction_error",
        "magnitude_error",
        "unit_error",
        "unit_omitted",
        "reason_copy_error",
        "invented_when_blank",
        "metric_error",
        "value_error",
        "any_error",
    ]
    return {
        "n": len(rows),
        "blank_logs": count(lambda x: x["blank_log"]),
        **{c: sum(r[c] or 0 for r in rows) for c in cols},
    }


def metric(rows, method):
    issues = [r for r in rows if r["gold"] != "S"]
    clean = [r for r in rows if r["gold"] == "S"]
    reviews = sum(r[method] == "R" for r in rows)
    correct = sum(r[method] == r["gold"] for r in rows)
    errors_accepted = sum(r[method] == "S" for r in issues)
    return dict(
        n=len(rows),
        clean=len(clean),
        errors=len(issues),
        exact=correct,
        review=reviews,
        correct_decisions=correct,
        decisions=len(rows) - reviews,
        false_accept=errors_accepted,
        false_alarm=sum(r[method] in ("N", "U", "B") for r in clean),
        accepted_clean=sum(r[method] == "S" for r in clean),
        detected=sum(r[method] == r["gold"] for r in issues),
        complete_pairs=sum(
            all(x[method] == x["gold"] for x in pair)
            for pair in byid(rows).values()
            if len(pair) == 2
        ),
    )


def byid(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["record"]].append(r)
    return by


def main():
    records = indexed(ROOT / "data/records.jsonl")
    claims = indexed(ROOT / "data/claims.jsonl")
    labels = indexed(ROOT / "data/labels.jsonl")
    assert (
        len(records) == 450
        and len(claims) == len(labels) == 900
        and claims.keys() == labels.keys()
    )
    outputs = {
        k: {
            role: inference(k, role)
            for role in ["explain", "judge", "choice", "few", "extract"]
        }
        for k in MODELS
    }
    rows = []
    explanations = []
    methods = ["grammar_plain", "grammar_signed", "oracle_plain", "oracle_signed"]
    for k in MODELS:
        methods.extend(
            [k + "_strict", k + "_choice", k + "_few", k + "_plain", k + "_signed"]
        )
    for i, c in claims.items():
        r = records[c["record"]]
        if r["split"] != "test":
            continue
        ref = labels[i]
        row = dict(
            id=i,
            record=r["id"],
            industry=r["industry"],
            metric=r["metric"],
            form=ref["style"],
            gold=ref["label"],
            edit=ref["edit"],
        )
        fields = grammar(c["text"], r)
        for signed in (False, True):
            suffix = "_signed" if signed else "_plain"
            row["grammar" + suffix] = verdict(fields, r, signed)
            # A component-only diagnostic. Slot values supplied by the generator, excluded from model rankings.
            from verify import check_reason

            state = check_reason(ref["phrase"], r, signed)
            row["oracle" + suffix] = (
                "R"
                if state is None
                else ("N" if ref["label"] == "N" else "S")
                if state
                else "U"
            )
        for key, obj in outputs.items():
            row[key + "_strict"] = judge(obj["judge"][i])
            row[key + "_choice"] = obj["choice"][i]
            row[key + "_few"] = obj["few"][i]
            fields = extraction(obj["extract"][i], c["text"])
            row[key + "_plain"] = verdict(fields, r, False)
            row[key + "_signed"] = verdict(fields, r, True)
        rows.append(row)
    for key, obj in outputs.items():
        for i, text in obj["explain"].items():
            r = records[i]
            explanations.append(
                dict(
                    id=i,
                    model=key,
                    industry=r["industry"],
                    blank_log=int(r["reason"] is None),
                    **assess_generation(r, text),
                )
            )
    assert len(rows) == 810 and len(explanations) == 810
    export("predictions.csv", rows)
    export("generator-audit.csv", explanations)
    scopes = ["all", "hotel", "transfer", "retail", "finance", "transport"]

    def filt(arr, s):
        return [
            r
            for r in arr
            if s == "all"
            or s == r["industry"]
            or (s == "transfer" and r["industry"] != "hotel")
        ]

    gen = [
        dict(
            scope=s,
            model=key,
            **summary([x for x in filt(explanations, s) if x["model"] == key]),
        )
        for s in scopes
        for key in MODELS
    ]
    report = [
        dict(scope=s, method=m, **metric(filt(rows, s), m))
        for s in scopes
        for m in methods
    ]
    breakdown = [
        dict(
            scope=s,
            edit=e,
            method=m,
            **metric([x for x in filt(rows, s) if x["edit"] == e], m),
        )
        for s in scopes
        for e in sorted(set(x["edit"] for x in rows))
        for m in methods
    ]
    # Compare exactly the same edited statements with and without the sign check.
    seen = {
        labels[i]["phrase"].casefold()
        for i, c in claims.items()
        if records[c["record"]]["split"] == "dev"
    }
    challenges = [x for x in rows if x["edit"] == "reversal"]
    groups = {
        "all_reversals": challenges,
        "hotel_reversals": [x for x in challenges if x["industry"] == "hotel"],
        "hotel_new_phrases": [
            x
            for x in challenges
            if x["industry"] == "hotel"
            and labels[x["id"]]["phrase"].casefold() not in seen
        ],
        "transfer_reversals": [x for x in challenges if x["industry"] != "hotel"],
    }
    rev = []
    for scope, items in groups.items():
        for method in methods:
            counts = collections.Counter(row[method] for row in items)
            rev.append(
                dict(
                    scope=scope,
                    method=method,
                    n=len(items),
                    **{code: counts[code] for code in "SNUBR"},
                )
            )
    export("reversals.csv", rev)
    export("generator-summary.csv", gen)
    export("summary.csv", report)
    export("by-edit.csv", breakdown)
    print("Statements", len(rows), "explanations", len(explanations))
    for r in report:
        if r["scope"] == "all":
            print(
                r["method"],
                r["exact"],
                r["review"],
                r["false_accept"],
                r["complete_pairs"],
            )
    for r in gen[:2]:
        print(r)


if __name__ == "__main__":
    main()
