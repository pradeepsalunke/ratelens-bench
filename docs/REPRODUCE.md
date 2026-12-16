# Reproduce the experiment

## Replay the published run

Use Python 3.9 or newer, with no packages, network, GPU or model downloads. Run from the repository root.

~~~sh
python3 -B -m unittest discover -s tests -v
python3 -B src/evaluate.py
~~~

The tests regenerate all three data files in a temporary folder, check the signed rule file's fingerprint, reconstruct numerical labels using fractions, validate every prompt hash and constrained probability vector, and replay the CSV tables. The second command rewrites the six derived CSV files in `results/` from the included JSONL files. The scores describe this saved run.

To make a reviewer packet use `python3 -B src/review.py ../review-round-1` with a fresh destination. Give reviewers only `review.csv` and [the instructions](REVIEW.md). Keep the mapping key apart. The packet includes both controlled statements and model explanations. No human scores are in this release.

## Repeat model inference

The reference environment was an Apple M5 Pro running Python 3.12 with [MLX LM](https://github.com/ml-explore/mlx-lm) 0.32.2 and MLX 0.32.5. See [pinned packages](../requirements-mlx.txt). Use a new run directory to preserve the saved results. The model files require roughly 5.5 GB of disk space in addition to the Python environment and runtime memory.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mlx.txt
hf download mlx-community/Qwen3-4B-Instruct-2507-4bit --revision 50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b --local-dir models/qwen
hf download mlx-community/SmolLM2-1.7B-Instruct --revision 464b438b25894353a54836ec5d5a09157e62aa71 --local-dir models/smol
(cd models && shasum -a 256 -c ../docs/MODELS.sha256)
mkdir ../ratelens-rerun
cp -R src data ../ratelens-rerun/
mkdir ../ratelens-rerun/results
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for model in qwen smol
do
  python -B ../ratelens-rerun/src/run_models.py "$model" "models/$model" || exit 1
  python -B ../ratelens-rerun/src/forced.py "$model" "models/$model" choice || exit 1
  python -B ../ratelens-rerun/src/forced.py "$model" "models/$model" few || exit 1
done
python -B ../ratelens-rerun/src/evaluate.py
~~~

The model runners use each tokenizer's own chat template with a single user message. See [the prompts](../src/run_models.py) and [the forced-choice runner](../src/forced.py). Greedy decoding uses seed 731, batch size 32, prefill batch 16 and limits of 56, 4 and 36 generated tokens for explanation, strict judge and extraction, respectively. The other judging conditions use batches of 16, reading the final unpadded prompt position and normalizing first-token logits within each example. The labels are each a single token. Treat these probabilities as relative to those five choices only.

The greedy runner resumes completed IDs if prompt hashes match. Always use a fresh directory when changing model, decoding settings or label handling. The forced-choice runner rewrites that condition's file. Hardware and software differences can affect outputs. The SHA-256 values in the results hash the UTF-8 user message before chat formatting. The released checkpoint fingerprints cover the exact downloaded files used for the reference run.

## Model provenance

- [Qwen3-4B-Instruct-2507, MLX 4-bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/tree/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b) based on [Qwen's original checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
- [SmolLM2-1.7B-Instruct, MLX](https://huggingface.co/mlx-community/SmolLM2-1.7B-Instruct/tree/464b438b25894353a54836ec5d5a09157e62aa71) based on [Hugging Face's original checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct).

Weights are excluded. Consult each model card for its terms.
