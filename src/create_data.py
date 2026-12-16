"""Generate a synthetic paired audit. Only test text and public facts enter model prompts."""

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = random.Random(71321)
errors = ["amount", "direction", "different_reason", "unsupported", "reversal"]
# Log strings are kept separate from the noun phrases used in candidate statements.
# Aliases are evaluation inputs, not part of the verifier.
anchors = {
    "festival": "festival scheduled",
    "convention": "convention confirmed",
    "group": "group booking added",
    "demand": "weaker demand",
    "weather": "severe weather",
    "policy": "policy introduced",
    "competitor": "competitor price cut",
    "pace": "faster booking pace",
    "override": "manager override applied",
}
phrases = {
    "festival": [
        "a scheduled festival",
        "a planned local festival",
        "a festival cancellation",
        "a scrapped street fair",
    ],
    "convention": [
        "a confirmed convention",
        "an announced convention",
        "a canceled conference",
        "a withdrawn convention",
    ],
    "group": [
        "an added group booking",
        "a newly secured room block",
        "a canceled group booking",
        "a released room block",
    ],
    "demand": [
        "weaker demand",
        "a decline in customer interest",
        "stronger demand",
        "a rebound in demand",
    ],
    "weather": [
        "severe weather",
        "worsening weather",
        "clearing weather",
        "a storm subsiding",
    ],
    "policy": [
        "a newly introduced policy",
        "a newly adopted policy",
        "a reversed policy",
        "a rollback of a rule change",
    ],
    "competitor": [
        "a competitor price cut",
        "a price reduction by a rival",
        "a competitor price increase",
        "a rival raising its fees",
    ],
    "pace": [
        "a faster booking pace",
        "an accelerating booking pace",
        "a slower booking pace",
        "a deceleration in booking velocity",
    ],
    "override": [
        "a manager override being applied",
        "an approved manual adjustment",
        "a manager override being removed",
        "a rescinded manual adjustment",
    ],
}
keys = list(anchors)
opposites = {
    "festival": [
        "a carnival being called off",
        "postponement of the street fair",
        "a scrapped neighborhood festival",
        "a festival cancellation",
        "the withdrawal of the festival",
        "an abandoned carnival",
        "a street fair postponed indefinitely",
    ],
    "convention": [
        "a canceled industry summit",
        "a congress being called off",
        "a postponed regional conference",
        "withdrawal of the convention",
        "the conference being scrapped",
        "a summit that fell through",
        "organizers abandoning the convention",
    ],
    "group": [
        "a canceled group stay",
        "a lost group reservation",
        "the group pulling out",
        "a room block being released",
        "a withdrawn block reservation",
        "a group canceling its stay",
        "the release of a room block",
    ],
    "demand": [
        "a surge in buyer interest",
        "increased demand for rooms",
        "an upturn in customer interest",
        "demand picking up",
        "stronger than expected demand",
        "a recovery in demand",
        "rising buyer interest",
    ],
    "weather": [
        "improving weather conditions",
        "a storm passing",
        "milder weather",
        "the weather clearing up",
        "the storm dying out",
        "an end to the blizzard",
        "easing snowfall",
    ],
    "policy": [
        "a policy rollback",
        "a regulation being repealed",
        "a rescinded policy",
        "withdrawal of a rule change",
        "a policy being revoked",
        "a new rule being abandoned",
        "a reversed policy decision",
    ],
    "competitor": [
        "a price hike by a rival",
        "a competitor raising rates",
        "a competing property charging more",
        "a competitor markup",
        "an increase in rival pricing",
        "higher prices at a competitor",
        "a rival moving prices upward",
    ],
    "pace": [
        "a slower pace of reservations",
        "a decrease in booking velocity",
        "a weakening booking pace",
        "reservation speed dropping",
        "a slowdown in booking pace",
        "bookings losing momentum",
        "a decelerating booking pace",
    ],
    "override": [
        "a manager override being lifted",
        "the cancellation of a manual adjustment",
        "a manager override being rescinded",
        "a reversed manual adjustment",
        "a revoked override",
        "a manual adjustment being undone",
        "the manager backing out of an override",
    ],
}
log_state = {"demand": -1, "competitor": -1}
hotel = [
    ("Room rate", "USD"),
    ("Bookings", "count"),
    ("Forecast occupancy", "pp"),
    ("Cancellations", "count"),
    ("RevPAR", "USD"),
]
domains = {
    "retail": [("Orders", "count"), ("Basket value", "USD"), ("Conversion rate", "pp")],
    "finance": [
        ("Revenue", "USD"),
        ("Operating costs", "USD"),
        ("Profit margin", "pp"),
    ],
    "transport": [("Fare", "USD"), ("Reservations", "count"), ("Load factor", "pp")],
}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:14]


def show(n, u):
    return {
        "count": str(n),
        "pp": str(n) + " percentage points",
        "percent": str(n) + "%",
        "USD": "$" + str(n),
    }[u]


def sentence(metric, amount, sign, u, why, form):
    n = show(amount, u)
    m = metric.lower()
    verb = "rose" if sign > 0 else "fell"
    if form == 0:
        s = f"{metric} {verb} by {n}"
    elif form == 1:
        s = metric + (" increased" if sign > 0 else " decreased") + f" by {n}"
    elif form == 2:
        s = f"The {m} " + ("climbed" if sign > 0 else "dropped") + f" by {n}"
    elif form == 3:
        s = (
            metric
            + (" were " if m.endswith("s") else " was ")
            + ("up" if sign > 0 else "down")
            + f" {n}"
        )
    elif form == 4:
        s = f"A " + ("rise" if sign > 0 else "fall") + f" of {n} in {m} was recorded"
    else:
        s = f"{metric} moved " + ("higher" if sign > 0 else "lower") + f" by {n}"
    return (
        s
        + (
            [
                " because of ",
                " due to ",
                " driven by ",
                " due to ",
                " because of ",
                " due to ",
            ][form]
            + why
            if why
            else ""
        )
        + "."
    )


def make():
    records = []
    claims = []
    answers = []
    seen = set()
    revs = {k: 0 for k in keys}

    def add(domain, metric, base, k, i, kind, part):
        uid = digest(f"case|{domain}|{metric}|{k}|{i}")
        s = R.choice([-1, 1])
        u = "percent" if base != "pp" and i % 3 == 1 else base
        size = R.randrange(2, 19) if u in ["pp", "percent"] else R.randrange(3, 57)
        if u == "percent":
            b = R.randrange(1, 31) * 100
            e = b + s * (b * size // 100)
        else:
            b = R.randrange(23, 78) if u == "pp" else R.randrange(70, 971)
            e = b + s * size
        log = anchors[k]
        named, alias, opposite, alt = phrases[k]
        missing = kind == "unsupported"
        reason = (alias if i % 2 else named) if not missing else ""
        form = 0 if part == "dev" else R.randrange(6)
        if domain != "hotel":
            log = log.replace("booking pace", "order pace")
            reason = reason.replace("booking pace", "order pace").replace(
                "rooms", "products"
            )
        rec = dict(
            id=uid,
            split=part,
            industry=domain,
            metric=metric,
            before=b,
            after=e,
            unit=u,
            reason=None if missing else log,
            category=None if missing else k,
            state=None if missing else log_state.get(k, 1),
        )
        records.append(rec)
        wrong = reason
        if kind == "different_reason":
            choices = (
                keys
                if domain == "hotel"
                else ["demand", "policy", "competitor", "override", "pace"]
            )
            new = R.choice([v for v in choices if v != k])
            wrong = phrases[new][0]
            if domain != "hotel":
                wrong = wrong.replace("booking pace", "order pace")
        if kind == "unsupported":
            wrong = (
                named.replace("booking pace", "order pace")
                if domain != "hotel"
                else named
            )
        if kind == "reversal":
            if part == "dev":
                wrong = opposite
            elif domain == "hotel":
                wrong = opposites[k][revs[k]]
                revs[k] += 1
            else:
                wrong = alt.replace("booking velocity", "order velocity")
        for change in [False, True]:
            amount = size + (R.randrange(1, 6) if change and kind == "amount" else 0)
            sign = -s if change and kind == "direction" else s
            phrase = wrong if change else reason
            text = sentence(metric, amount, sign, u, phrase, form)
            cid = digest(uid + "|" + text)
            assert cid not in seen
            seen.add(cid)
            claims.append(dict(id=cid, record=uid, text=text))
            answers.append(
                dict(
                    id=cid,
                    label="S"
                    if not change
                    else "N"
                    if kind in ("direction", "amount")
                    else "U",
                    edit=kind if change else "clean",
                    style=form,
                    design_reason=k,
                    phrase=phrase,
                )
            )

    for j, k in enumerate(keys):
        for m, (name, u) in enumerate(hotel):
            add("hotel", name, u, k, 0, errors[(m + j) % 5], "dev")
            for i in range(1, 8):
                add("hotel", name, u, k, i, errors[(m + j + i) % 5], "test")
    assert set(revs.values()) == {7}
    for d, metrics in domains.items():
        for i in range(30):
            name, u = metrics[i % 3]
            k = ["demand", "policy", "competitor", "override", "pace"][
                (i % 5 + i // 5) % 5
            ]
            add(d, name, u, k, i + 1, errors[i % 5], "test")
    for items, out in [(records, "records"), (claims, "claims"), (answers, "labels")]:
        R.shuffle(items)
        with (ROOT / "data" / f"{out}.jsonl").open("w") as f:
            for x in items:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(len(records), "records,", len(claims), "paired statements")


if __name__ == "__main__":
    make()
