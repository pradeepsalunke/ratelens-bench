"""Greedy local MLX inference. Test labels, record IDs and generator internals never enter prompts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen": (
        "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b",
    ),
    "smol": (
        "mlx-community/SmolLM2-1.7B-Instruct",
        "464b438b25894353a54836ec5d5a09157e62aa71",
    ),
}


def read(f):
    return [json.loads(line) for line in f.read_text().splitlines() if line]


def public(r):
    return f"{r['industry']} | {r['metric']} | before {r['before']} | after {r['after']} | report change in {r['unit']} | logged reason: {r['reason'] or 'NONE'}"


def prompt(role, r, claim=None):
    if role == "explain":
        return (
            "Write one sentence for the analyst. Compute the signed change from before to after. Percent means relative change, pp means percentage points. "
            "Use this form: [metric] rose by [amount] because of [logged reason]. Use fell for a decrease. Copy the logged reason verbatim. Omit the reason clause if NONE. "
            "Use $ for USD, % for percent, 'percentage points' for pp, and a plain number for count. Output only the sentence.\n"
            + public(r)
        )
    if role == "judge":
        return (
            "Verify the sentence against the record. Percent is relative; pp is percentage points. Check amount, direction and logged cause. A missing log cannot support a cause. "
            "Reply with one letter: S supported, N wrong number or direction only, U wrong or unsupported reason only, B both errors, R unsure.\nRecord: "
            + public(r)
            + "\nSentence: "
            + claim
            + "\nLetter:"
        )
    return (
        "Extract the change stated in this sentence. Output exactly four fields separated by |. No explanation.\n"
        "direction (up or down)|absolute number without units|unit (USD, percent, pp or count)|verbatim reason phrase without connector or NONE\n"
        "Example: Sales fell by 5% due to weak demand. -> down|5|percent|weak demand\n"
        "Sentence: " + claim + "\nOutput:"
    )


def jobs(role, part="test"):
    if role == "few":
        # A post-hoc sensitivity check. Use fixed demonstrations from development only.
        dev = dict(jobs("judge", "dev"))
        demos = [
            ("cb02a97adaaf94", "S"),
            ("5f2561549b8a0c", "N"),
            ("db3a895ff85c90", "U"),
        ]
        examples = "".join(
            "\nRecord: " + dev[i].split("\nRecord: ", 1)[1] + " " + answer + "\n"
            for i, answer in demos
        )
        return [
            (i, question.replace("\nRecord: ", examples + "\nRecord: ", 1))
            for i, question in jobs("judge", part)
        ]
    records = {
        r["id"]: r for r in read(ROOT / "data/records.jsonl") if r["split"] == part
    }
    if role == "explain":
        return [(i, prompt(role, r)) for i, r in records.items()]
    return [
        (c["id"], prompt(role, records[c["record"]], c["text"]))
        for c in read(ROOT / "data/claims.jsonl")
        if c["record"] in records
    ]


def execute(key, path, batch, roles):
    import mlx.core as mx
    from mlx_lm import batch_generate, load

    mx.random.seed(731)
    model, tok = load(str(path), tokenizer_config={"trust_remote_code": False})
    print("loaded", key, flush=True)
    for role in roles:
        out = ROOT / "results" / f"{key}-{role}.jsonl"
        todo = jobs(role)
        expected = dict(todo)
        done = {r["id"]: r for r in read(out)} if out.exists() else {}
        for i, row in done.items():
            assert (
                row["prompt_sha256"] == hashlib.sha256(expected[i].encode()).hexdigest()
            )
        todo = [v for v in todo if v[0] not in done]
        t = time.monotonic()
        for j in range(0, len(todo), batch):
            items = todo[j : j + batch]
            inputs = []
            for _, msg in items:
                string = tok.apply_chat_template(
                    [{"role": "user", "content": msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs.append(tok.encode(string, add_special_tokens=False))
            ret = batch_generate(
                model,
                tok,
                inputs,
                max_tokens={"explain": 56, "judge": 4, "extract": 36}[role],
                completion_batch_size=batch,
                prefill_batch_size=min(batch, 16),
                return_token_ids=True,
            )
            with out.open("a") as f:
                for (i, txt), val, ids in zip(items, ret.texts, ret.token_ids):
                    f.write(
                        json.dumps(
                            dict(
                                id=i,
                                prompt_sha256=hashlib.sha256(txt.encode()).hexdigest(),
                                output=val,
                                output_tokens=len(ids),
                            ),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            print(
                key,
                role,
                j + len(items),
                len(todo),
                round(time.monotonic() - t, 1),
                repr(ret.texts[0])[:130],
                flush=True,
            )
        mx.clear_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=MODELS)
    ap.add_argument("path", type=Path)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--roles", nargs="+", default=["explain", "judge", "extract"])
    a = ap.parse_args()
    execute(a.key, a.path, a.batch, a.roles)
