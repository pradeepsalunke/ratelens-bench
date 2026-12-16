"""Supplement the strict four-token judge with first-token constrained classification."""

import hashlib
import json
import sys

from run_models import ROOT, jobs


def run(key, path, role="choice"):
    assert role in ("choice", "few")
    import mlx.core as mx
    from mlx_lm import load

    model, tok = load(path, tokenizer_config={"trust_remote_code": False})
    letters = "SNUBR"
    choices = [tok.encode(x, add_special_tokens=False) for x in letters]
    assert all(len(v) == 1 for v in choices)
    columns = mx.array([v[0] for v in choices])
    inputs = jobs("judge" if role == "choice" else role)
    with (ROOT / "results" / f"{key}-{role}.jsonl").open("w") as f:
        for i in range(0, len(inputs), 16):
            batch = inputs[i : i + 16]
            token_lists = []
            for _, msg in batch:
                seq = tok.apply_chat_template(
                    [{"role": "user", "content": msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                token_lists.append(tok.encode(seq, add_special_tokens=False))
            length = max(map(len, token_lists))
            # Right padding cannot affect earlier tokens in a causal language model.
            x = mx.array(
                [
                    tokens + [tok.eos_token_id] * (length - len(tokens))
                    for tokens in token_lists
                ]
            )
            offsets = mx.array([len(ids) - 1 for ids in token_lists])
            logits = model(x)[mx.arange(len(batch)), offsets][:, columns].astype(
                mx.float32
            )
            vals = mx.softmax(logits, axis=-1).tolist()
            assert all(abs(sum(v) - 1.0) < 1e-5 for v in vals)
            for (uid, prompt), v in zip(batch, vals):
                probs = dict(zip(letters, v))
                f.write(
                    json.dumps(
                        dict(
                            id=uid,
                            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                            output=max(probs, key=probs.get),
                            probabilities=probs,
                        )
                    )
                    + "\n"
                )
            if i % 128 == 0:
                print(key, i, len(inputs), flush=True)
    print("done", key)


if __name__ == "__main__":
    run(*sys.argv[1:])
