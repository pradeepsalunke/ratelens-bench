"""Post-hoc format sensitivity. Score two constrained Boolean fields independently."""

from inference import BASE, HERE, old, digest, rows
import json, sys


def question(r, c, field):
    common = (
        "Evidence: "
        + old.public(r)
        + " | category: "
        + str(r["category"] or "NONE")
        + " | state: "
        + (format(r["state"], "+d") if r["state"] else "NONE")
        + "\nClaim: "
        + c["text"]
        + "\n"
    )
    if field == "numeric_error":
        ask = (
            "Does the claim contain a numerical error? Check only sign, magnitude and unit. Ignore the reason. "
            "Use after minus before. For percent, multiply this difference by 100 and divide by before. Percentage points (pp) use the difference directly. "
            "Answer true if any numerical field is wrong and false if all are correct."
        )
    else:
        ask = (
            "Does the stated reason contradict the log or lack support? Ignore the numbers. "
            "State +1 means active, added, rising or severe; -1 means removed, falling or clearing. A reversal counts as a contradiction. "
            "Answer true for a different, missing-from-log or reversed reason. Answer false for a matching paraphrase or if the sentence makes no reason claim."
        )
    return common + ask + '\nReturn JSON with a single Boolean field "' + field + '".'


def tasks(field):
    facts = {
        x["id"]: x for x in rows(BASE / "data/records.jsonl") if x["split"] == "test"
    }
    return [
        (c["id"], question(facts[c["record"]], c, field))
        for c in rows(BASE / "data/claims.jsonl")
        if c["record"] in facts
    ]


def run(path):
    import mlx.core as mx
    from mlx_lm import load

    mx.random.seed(731)
    model, tok = load(path, tokenizer_config={"trust_remote_code": False})
    enc = lambda text: tok.encode(text, add_special_tokens=False)
    options = [enc(s) for s in ("false", "true")]
    assert all(len(x) == 1 for x in options)
    ids = mx.array([x[0] for x in options])
    for field in ["numeric_error", "reason_error"]:
        dest = HERE / ("qwen30-" + field + ".jsonl")
        done = (
            {q["id"]: q["prompt_sha256"] for q in rows(dest)} if dest.exists() else {}
        )
        jobs = tasks(field)
        assert all(done[i] == digest(msg) for i, msg in jobs if i in done)
        jobs = [q for q in jobs if q[0] not in done]
        with dest.open("a") as f:
            for start in range(0, len(jobs), 8):
                group = jobs[start : start + 8]
                texts = [
                    tok.apply_chat_template(
                        [{"role": "user", "content": s}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    + '{"'
                    + field
                    + '":'
                    for _, s in group
                ]
                items = list(map(enc, texts))
                width = max(map(len, items))
                x = mx.array([t + [tok.eos_token_id] * (width - len(t)) for t in items])
                last = mx.array([len(t) - 1 for t in items])
                logits = model(x)[mx.arange(len(group)), last][:, ids].astype(
                    mx.float32
                )
                for (uid, msg), (p0, p1) in zip(
                    group, mx.softmax(logits, axis=-1).tolist()
                ):
                    assert abs(p0 + p1 - 1) < 1e-5
                    f.write(
                        json.dumps(
                            dict(
                                id=uid,
                                prompt_sha256=digest(msg),
                                output={field: p1 > p0},
                                p_true=p1,
                            )
                        )
                        + "\n"
                    )
                if start % 128 == 0:
                    f.flush()
                    print(field, start, len(jobs), flush=True)
        print(field, "complete", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
