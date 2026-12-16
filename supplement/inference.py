"""Local, reproducible matched-input evaluation for the RateLens-Bench v1.0.0 files."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))
import run_models as old


def rows(file):
    return [json.loads(x) for x in file.read_text().splitlines() if x]


def digest(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def judge_prompt(r, c):
    # The reason and numeric direction are independent. No gold annotation fields are used.
    return (
        "Check the claim against the log. Return one JSON object with verdict S (supported), N (numeric error only), U (reason error only), or B (both errors). "
        "Check sign, amount and unit. Change = after minus before. Percent = 100 times change divided by before. pp = percentage points. "
        "Check any asserted cause against logged topic and event state. Accept paraphrases. Reversed events or causes absent from the log are wrong. "
        "State +1 means added, active, rising or severe; -1 means removed, falling or clearing. The metric can move independently. "
        "No cause is required.\nLog: "
        + old.public(r)
        + " | category: "
        + str(r["category"] or "NONE")
        + " | state: "
        + (format(r["state"], "+d") if r["state"] else "NONE")
        + "\nClaim: "
        + c["text"]
        + '\nOutput one of {"verdict":"S"}, {"verdict":"N"}, {"verdict":"U"}, {"verdict":"B"}.'
    )


def prompts(task):
    if task in ("explain", "extract"):
        return old.jobs(task)
    assert task == "judge"
    facts = {
        r["id"]: r for r in rows(BASE / "data/records.jsonl") if r["split"] == "test"
    }
    return [
        (c["id"], judge_prompt(facts[c["record"]], c))
        for c in rows(BASE / "data/claims.jsonl")
        if c["record"] in facts
    ]


def predict(model, tok, jobs, task, batch):
    import mlx.core as mx
    from mlx_lm import batch_generate

    letters = "SNUB"

    def enc(txt):
        return tok.encode(txt, add_special_tokens=False)

    def fmt(msg):
        return tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    if task == "judge":
        options = [enc(x) for x in letters]
        assert all(len(x) == 1 for x in options)
        indices = mx.array([x[0] for x in options])
    for start in range(0, len(jobs), batch):
        group = jobs[start : start + batch]
        ids = [
            enc(fmt(s) + ('{"verdict":"' if task == "judge" else "")) for _, s in group
        ]
        if task == "judge":
            width = max(map(len, ids))
            mat = mx.array([x + [tok.eos_token_id] * (width - len(x)) for x in ids])
            last = mx.array([len(v) - 1 for v in ids])
            logits = model(mat)[mx.arange(len(ids)), last][:, indices].astype(
                mx.float32
            )
            prob = mx.softmax(logits, axis=-1).tolist()
            for (uid, msg), p in zip(group, prob):
                assert abs(sum(p) - 1) < 1e-5
                dist = dict(zip(letters, p))
                yield dict(
                    id=uid,
                    prompt_sha256=digest(msg),
                    output=dict(verdict=max(dist, key=dist.get)),
                    probabilities=dist,
                )
        else:
            ret = batch_generate(
                model,
                tok,
                ids,
                max_tokens={"explain": 56, "extract": 36}[task],
                completion_batch_size=batch,
                prefill_batch_size=min(batch, 16),
                return_token_ids=True,
            )
            for (uid, msg), val, seq in zip(group, ret.texts, ret.token_ids):
                yield dict(
                    id=uid,
                    prompt_sha256=digest(msg),
                    output=val,
                    output_tokens=len(seq),
                )


def run(key, path, roles, smoke=False):
    import mlx.core as mx
    from mlx_lm import load

    mx.random.seed(731)
    model, tok = load(path, tokenizer_config={"trust_remote_code": False})
    for task in roles:
        jobs = prompts(task)
        batch = 8 if task == "judge" else 32
        if smoke:
            print(
                key, task, next(predict(model, tok, jobs[:2], task, batch)), flush=True
            )
            continue
        dest = HERE / f"{key}-{task}.jsonl"
        done = (
            {r["id"]: r["prompt_sha256"] for r in rows(dest)} if dest.exists() else {}
        )
        assert all(digest(x) == done[i] for i, x in jobs if i in done)
        todo = [pair for pair in jobs if pair[0] not in done]
        t = time.monotonic()
        with dest.open("a") as f:
            for j, r in enumerate(predict(model, tok, todo, task, batch), 1):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                if j % batch == 0 or j == len(todo):
                    f.flush()
                    print(
                        key,
                        task,
                        j,
                        len(todo),
                        round(time.monotonic() - t, 1),
                        flush=True,
                    )
        mx.clear_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["coder32", "qwen30"])
    ap.add_argument("path")
    ap.add_argument("tasks", nargs="+", choices=["judge", "explain", "extract"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run(args.model, args.path, args.tasks, args.smoke)
