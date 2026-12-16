"""Supplementary analyses for the public v1.0.0 data. Standard library only."""

import collections
import csv
import random
import re
import sys
from decimal import Decimal

from inference import BASE, HERE, digest, prompts, rows

from evaluate import assess_generation
from verify import extraction, target, verdict


def index(seq):
    a = {r["id"]: r for r in seq}
    assert len(a) == len(seq)
    return a


def csvrows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def save(name, items):
    with (HERE / (name + ".csv")).open("w", newline="") as f:
        d = csv.DictWriter(f, list(items[0]), lineterminator="\n")
        d.writeheader()
        d.writerows(items)


def valid(k, task):
    s = index(rows(HERE / f"{k}-{task}.jsonl"))
    p = dict(prompts(task))
    assert set(s) == set(p)
    for i, x in s.items():
        assert digest(p[i]) == x["prompt_sha256"]
        if task == "judge":
            v = x["probabilities"]
            assert (
                set(v) == set("SNUB")
                and min(v.values()) >= 0
                and abs(sum(v.values()) - 1) < 1e-5
            )
            assert x["output"] == {"verdict": max(v, key=v.get)}
    return s


def template_control(text, record):
    """Post-hoc template-aware comparator. This is specific to the six test families."""
    parts = re.split(
        r" (?:because of|due to|driven by) ", text.lower().rstrip("."), maxsplit=1
    )
    metric = re.escape(record["metric"].lower())
    value = r"(?P<dollar>\$?)(?P<num>\d+(?:\.\d+)?)(?P<unit>%| percentage points?)?"
    family = [
        rf"(?:the )?{metric} (?P<v>rose|fell|increased|decreased|climbed|dropped) by {value}",
        rf"{metric} (?:was|were) (?P<v>up|down) {value}",
        rf"a (?P<v>rise|fall) of {value} in {metric} was recorded",
        rf"{metric} moved (?P<v>higher|lower) by {value}",
    ]
    for pat in family:
        match = re.fullmatch(pat, parts[0])
        if not match:
            continue
        v = match.groupdict()
        sign = (
            "up"
            if v["v"] in ("rose", "increased", "climbed", "up", "rise", "higher")
            else "down"
        )
        unit = (
            "USD"
            if v["dollar"]
            else "percent"
            if v["unit"] == "%"
            else "pp"
            if v["unit"]
            else "count"
        )
        return verdict(
            (sign, v["num"], unit, parts[1] if len(parts) > 1 else ""), record, True
        )
    return "R"


def boundary(text, fields):
    # Exploratory change. Never inspect source logs, IDs, gold labels, or amount accuracy here.
    if not fields:
        return None
    m = re.search(
        r"\b(?:because of|due to|driven by|thanks to)\s+(.+?)\.?$", text, re.I
    )
    if m:
        if not fields[3] or fields[3].lower() not in m[1].lower():
            return None
        return fields
    # Restrict absence inference to the closed single-clause language of these tests.
    if re.search(
        r"(?:\d+(?:\.\d+)?(?:%| percentage points?)?| in [a-z ]+ was recorded)\.$",
        text,
        re.I,
    ):
        return (*fields[:3], "")
    return None


def count_errors(i, old, fields, text, r):
    sign, num, unit, why = fields
    q = target(r)
    absent = bool(
        why
        and not r["reason"]
        and not re.search(r"\b(?:because of|due to|driven by)\b", text, re.I)
    )
    flags = dict(
        spurious_cause=int(absent),
        wrong_unit=int(unit != r["unit"]),
        wrong_direction=int(("up" if q > 0 else "down") != sign),
        wrong_magnitude=int(abs(q) != Decimal(num)),
    )
    return dict(
        id=i,
        industry=r["industry"],
        text=text,
        logged_reason=r["reason"] or "NONE",
        extracted_reason=why,
        expected_unit=r["unit"],
        extracted_unit=unit,
        original=old,
        **flags,
    )


def generator(r, text):
    # Programmatic lower bound. Refuse to infer an error from an unparsed format.
    original = assess_generation(r, text)
    empty = int(r["reason"] is None)
    features = [
        "value",
        "explicit_unit",
        "invented_cause",
        "missing_unit",
        "placeholder",
        "noncanonical_unit",
        "nonverbatim",
        "semantic_review",
        "content",
        "formatting",
    ]
    if original["unparsed"]:
        return dict(
            blank=empty, unparsed=1, **{x: "" for x in features}, outcome="review"
        )
    s = text.strip().rstrip(".")
    main, _, reason = s.partition(" because of ")
    amount = main.split(" by ")[-1].replace(",", "").strip()
    # Classify omitted markings separately from an explicit conflicting unit.
    bare = bool(re.fullmatch(r"-?\d+(?:\.\d+)?", amount))
    missing = bare and r["unit"] != "count"
    wrong = bool(original["unit_error"]) and not missing
    placeholder = reason.lower().strip() in ("none", "no logged reason")
    alias = bool(
        re.search(r" (usd|pp|points|dollars|count|orders|%)$", amount, re.I)
    ) and not amount.lower().endswith("percentage points")
    copydiff = bool(r["reason"]) and reason.strip().casefold() != r["reason"].casefold()
    uncertain = bool(
        original["metric_error"] or (r["reason"] and original["reason_copy_error"])
    )
    content = bool(original["value_error"] or wrong or original["invented_when_blank"])
    formatting = bool(missing or placeholder or alias or copydiff)
    out = (
        "content_and_format"
        if content and formatting
        else "content_only"
        if content
        else "review"
        if uncertain
        else "format_only"
        if formatting
        else "pass"
    )
    bits = [
        original["value_error"],
        wrong,
        original["invented_when_blank"],
        missing,
        placeholder,
        alias,
        copydiff,
        uncertain,
        content,
        formatting,
    ]
    return dict(
        blank=empty, unparsed=0, **dict(zip(features, map(int, bits))), outcome=out
    )


def audit(facts, gens):
    results = []
    for k, d in gens.items():
        assert len(d) == 405
        for i, g in d.items():
            r = facts[i]
            results.append(
                dict(model=k, id=i, industry=r["industry"], **generator(r, g["output"]))
            )
    save("generation-items", results)
    allrows = []
    for k in gens:
        for scope in ("all", "hotel", "other"):
            sub = [
                x
                for x in results
                if x["model"] == k
                and (scope == "all" or (x["industry"] == "hotel") == (scope == "hotel"))
            ]
            a = {c: sum(x[c] or 0 for x in sub) for c in list(results[0])[3:-1]}
            z = {
                c: sum(x["outcome"] == c for x in sub)
                for c in [
                    "pass",
                    "format_only",
                    "content_only",
                    "content_and_format",
                    "review",
                ]
            }
            assert sum(z.values()) == len(sub)
            allrows.append(dict(model=k, scope=scope, n=len(sub), **a, **z))
    save("generation-summary", allrows)


def metrics(scored, methods):
    summary = []
    classes = []
    confusion = []
    for scope in ("all", "hotel", "other", "retail", "finance", "transport"):
        a = [
            r
            for r in scored
            if scope == "all"
            or scope == r["industry"]
            or (scope == "other" and r["industry"] != "hotel")
        ]
        for k in methods:
            n = len(a)
            matrix = collections.Counter((r["gold"], r[k]) for r in a)
            exact = sum(r[k] == r["gold"] for r in a)
            review = sum(r[k] == "R" for r in a)
            alarms = sum(r[k] in "NUB" and r["gold"] == "S" for r in a)
            fa = sum(r[k] == "S" and r["gold"] != "S" for r in a)
            ok = collections.Counter(r["record"] for r in a if r[k] == r["gold"])
            coverage = (n - review) / n
            summary.append(
                dict(
                    scope=scope,
                    method=k,
                    n=n,
                    exact=exact,
                    accuracy=exact / n,
                    coverage=coverage,
                    review=review,
                    false_alarm=alarms,
                    false_accept=fa,
                    pairs=sum(x == 2 for x in ok.values()),
                )
            )
            for col in "SNUBR":
                confusion.append(
                    dict(
                        scope=scope,
                        method=k,
                        prediction=col,
                        **{"gold_" + y: matrix[y, col] for y in "SNU"},
                    )
                )
            for label in "SNU":
                gold = sum(r["gold"] == label for r in a)
                positive = sum(r[k] == label for r in a)
                tp = matrix[label, label]
                classes.append(
                    dict(
                        scope=scope,
                        method=k,
                        label=label,
                        support=gold,
                        predicted=positive,
                        true_positive=tp,
                        precision=tp / positive if positive else "",
                        recall=tp / gold if gold else "",
                        f1=2 * tp / (gold + positive) if gold + positive else "",
                    )
                )
    save("scores", summary)
    save("classes", classes)
    save("confusion", confusion)


def curve(scored, rankings):
    # All tied scores enter as a group. R remains permanently deferred.
    out = []
    summary = []
    for k, confidence in rankings.items():
        groups = collections.defaultdict(list)
        for r in scored:
            if r[k] == "R":
                continue
            groups[confidence(r)].append(r)
        n = 0
        wrong = 0
        area = 0
        for p in sorted(groups, reverse=True):
            n += len(groups[p])
            wrong += sum(q[k] != q["gold"] for q in groups[p])
            risk = wrong / n
            area += risk * len(groups[p]) / len(scored)
            out.append(
                dict(
                    method=k,
                    threshold=p,
                    decisions=n,
                    wrong=wrong,
                    coverage=n / len(scored),
                    risk=risk,
                )
            )
        for t in (0.25, 0.50, 0.75, 0.90, 1.0):
            z = next((v for v in out if v["method"] == k and v["coverage"] >= t), None)
            summary.append(
                dict(
                    method=k,
                    target=t,
                    actual=z["coverage"] if z else "",
                    risk=z["risk"] if z else "",
                    max_coverage=n / len(scored),
                    area_to_max=area,
                )
            )
    save("risk-coverage", out)
    save("operating-points", summary)


def paired(scored):
    # Sample complete records to preserve dependence inside each pair. Synthetic sample variability only.
    ans = []
    for right, left in [
        ("qwen30_signed", "qwen_signed"),
        ("qwen_guard", "qwen_signed"),
        ("qwen30_guard", "qwen30_signed"),
        ("qwen30_signed", "qwen30_judge"),
        ("qwen30_signed", "coder32_judge"),
    ]:
        delta = collections.Counter()
        for r in scored:
            delta[r["record"]] += int(r[right] == r["gold"]) - int(r[left] == r["gold"])
        diff = list(delta.values())
        rng = random.Random(61421)
        boots = sorted(
            sum(rng.choices(diff, k=len(diff))) / (2 * len(diff)) for _ in range(4000)
        )
        ans.append(
            dict(
                method=right,
                reference=left,
                delta=sum(diff) / (2 * len(diff)),
                low=boots[99],
                high=boots[3899],
                records=len(diff),
            )
        )
    save("paired", ans)


def split_judge():
    from binary import tasks

    out = {}
    for field in ("numeric_error", "reason_error"):
        outputs = index(rows(HERE / ("qwen30-" + field + ".jsonl")))
        check = dict(tasks(field))
        assert set(check) == set(outputs)
        for i, x in outputs.items():
            assert digest(check[i]) == x["prompt_sha256"]
            assert isinstance(x["output"][field], bool)
            v = x["p_true"]
            assert 0 <= v <= 1 and (
                abs(v - 0.5) < 1e-7 or x["output"][field] == (v > 0.5)
            )
        out[field] = outputs
    return out


def main(partial=False):
    facts = index(rows(BASE / "data/records.jsonl"))
    claims = index(rows(BASE / "data/claims.jsonl"))
    labels = index(rows(BASE / "data/labels.jsonl"))
    pred = csvrows(BASE / "results/predictions.csv")
    assert len(pred) == 810
    dev = {
        labels[i]["phrase"].lower()
        for i, c in claims.items()
        if facts[c["record"]]["split"] == "dev"
    }
    raw = index(rows(BASE / "results/qwen-extract.jsonl"))
    known = {
        k: index(rows(BASE / f"results/{k}-explain.jsonl")) for k in ("qwen", "smol")
    }
    judges = {} if partial else {k: valid(k, "judge") for k in ("coder32", "qwen30")}
    extractors = {"qwen": raw}
    if not partial:
        extractors["qwen30"] = valid("qwen30", "extract")
        known["qwen30"] = valid("qwen30", "explain")
    audit(facts, known)
    base = ["grammar_signed", "smol_signed", "qwen_choice", "qwen_few", "qwen_plain"]
    methods = (
        base
        + ["template_control"]
        + [k + "_judge" for k in judges]
        + [k + "_" + mode for k in extractors for mode in ("signed", "guard")]
    )
    if not partial:
        binary = split_judge()
        methods.append("qwen30_split")
    scored = []
    false = []
    for p in pred:
        i = p["id"]
        r = facts[p["record"]]
        c = claims[i]["text"]
        l = labels[i]
        assert (
            p["gold"] == l["label"]
            and claims[i]["record"] == p["record"]
            and r["split"] == "test"
        )
        d = {k: p[k] for k in ("id", "record", "industry", "edit", "gold", *base)}
        d["template_control"] = template_control(c, r)
        for k, j in judges.items():
            d[k + "_judge"] = j[i]["output"]["verdict"]
        if not partial:
            n, u = [
                int(binary[k][i]["output"][k])
                for k in ("numeric_error", "reason_error")
            ]
            d["qwen30_split"] = "SNUB"[n + 2 * u]
        for k, ext in extractors.items():
            f = extraction(ext[i]["output"], c)
            d[k + "_signed"] = verdict(f, r, True)
            d[k + "_guard"] = verdict(boundary(c, f), r, True)
            if k == "qwen":
                assert p["qwen_signed"] == d[k + "_signed"]
                if d["gold"] == "S" and d[k + "_signed"] in "NUB":
                    false.append(count_errors(i, d[k + "_signed"], f, c, r))
        scored.append(d)
    for a in false:
        d = next(x for x in scored if x["id"] == a["id"])
        for k in methods:
            if k.endswith(("guard", "signed")):
                a[k] = d[k]
    assert len(false) == 87
    save("false-alarms", false)
    save("verdicts", scored)
    metrics(scored, methods)
    sub = [
        v
        for v in scored
        if v["edit"] == "reversal"
        and v["industry"] == "hotel"
        and labels[v["id"]]["phrase"].lower() not in dev
    ]
    assert len(sub) == 62
    save(
        "novel-reversals",
        [
            dict(method=m, **{x: sum(v[m] == x for v in sub) for x in "SNUBR"})
            for m in methods
        ],
    )
    if not partial:

        def ranker(method, k):
            return lambda v: judges[k][v["id"]]["probabilities"][v[method]]

        ranks = {k + "_judge": ranker(k + "_judge", k) for k in judges}
        for m in ("qwen_signed", "qwen_guard", "qwen30_signed", "qwen30_guard"):
            ranks[m] = ranker(m, "qwen30")

        def weaker_probability(v):
            probs = [
                binary[k][v["id"]]["p_true"] for k in ("numeric_error", "reason_error")
            ]
            return min(max(p, 1 - p) for p in probs)

        ranks["qwen30_split"] = weaker_probability
        curve(scored, ranks)
        paired(scored)


if __name__ == "__main__":
    main("--partial" in sys.argv)
