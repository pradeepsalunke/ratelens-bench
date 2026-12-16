# RateLens-Bench v1.1 evaluation supplement

The 450 records and 900 paired statements are identical to v1.0.0. This supplement adds 4,455 saved model outputs, including a new generator, an extractor and two judges. It also includes two Boolean decisions per test statement in an exploratory judging condition. No human annotation results are included.

## Replay offline

Run from the repository root. Python 3.9 or newer suffices. The main test suite checks the original tables. The supplement verifies the new prompts and files and checks for exact replay in a temporary directory.

~~~sh
python3 -B -m unittest discover -s tests -v
python3 -B -m unittest discover -s supplement -v
python3 -B supplement/analyze.py
~~~

The optional chart builder uses ReportLab. The figure in this directory was rendered from [risk-coverage.csv](risk-coverage.csv). Run `python3 -B supplement/figure.py` with ReportLab installed to recreate the vector PDF.

## What changed

- The 32B code model and 30B instruction model each judge 810 test statements. Both receive the raw record, category and event state. No test label, statement partner, identifier, edit, or gold span enters the prompt. The runner prefixes a JSON object and normalizes the four first-token logits S, N, U and B. The model picks the value. The runner supplies syntax. This constrained classification prevents malformed JSON. It does not test unconstrained explanations or model reasoning.
- After observing strong label preference, we asked the 30B model independently about numeric and reason errors, one Boolean per field. The split condition differs in both wording and number of calls. It is an exploratory comparison.
- The 30B model also receives the original extraction and explanation prompts from [v1.0](../src/run_models.py). The extraction prompt receives only the statement. The same frozen verifier scores its slots. Generation uses only the public record.
- A post-hoc reason boundary check clears spurious reason fields when a simple sentence ends with a value or a recorded change and has no causal connector. If a connector is present but the extracted reason is empty or outside the reason clause, the system defers. This check assumes the benchmark's closed language. It can be unsafe for unrestricted text.
- A six-form grammar provides a second post-hoc comparator. It handles all six known sentence families, then uses the frozen signed checker. It sees the same coded information as the hybrids. It is deliberately tailored to the test design and is not an estimate of real-world performance.

## Scores

| Method | Exact / 810 | Reviews | Clean flagged / 405 | Edited accepted / 405 | Both labels right / 405 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32B code judge | 97 | 0 | 315 | 7 | 4 |
| 30B judge | 413 | 0 | 142 | 46 | 87 |
| 30B split judge | 158 | 0 | 292 | 28 | 12 |
| 4B extraction | 662 | 53 | 87 | 0 | 269 |
| 4B plus boundary check | 734 | 53 | 15 | 0 | 339 |
| 30B extraction | 693 | 27 | 85 | 0 | 293 |
| 30B plus boundary check | 771 | 27 | 7 | 0 | 369 |
| Six-form grammar | 789 | 21 | 0 | 0 | 384 |

**Why the judges need a caveat.** The 32B model predicted both errors 650 times. The gold design contains no double errors. The 30B model scored 51.0% under the four-way format and 19.5% using separate decisions. Model size and a valid schema alone did not produce a reliable judge. The two judges share a family. The coding checkpoint was trained for a different task. These results describe specific prompts, quantizations and constrained decoding.

**Why the extractor matters.** Among the [87 original false alarms](false-alarms.csv), 72 came only from a spurious reason, ten only from a wrong unit, two only from a wrong direction and three from a spurious reason plus a wrong unit. For “Cancellations rose by 18%,” the 4B model put “rose” in the reason field. The empty log made that look like an unsupported assertion. The boundary test corrected 72 of those 87. All the new analyses reuse public test examples. They need independent replication.

- [Verdicts](verdicts.csv), [scores by industry](scores.csv) and [confusion counts](confusion.csv) include all predictions. Reviews count as exact-label misses. Pairs count only when both statements are correct.
- [Per-class precision, recall and F1](classes.csv) cover S (405), N (162) and U (243) in the full test. Blank precision means no positive predictions. B and R are included in the confusion matrix. Neither has positive gold support. Precision is TP / predicted, recall is TP / gold and F1 is 2 TP / (predicted + gold).
- [Novel-phrase reversals](novel-reversals.csv) use the same 62 hotel statements whose reversal spans are absent from development. The term novel is limited to this exact comparison.
- [Paired differences](paired.csv) use 4,000 percentile bootstrap draws of entire record pairs with seed 61421. Intervals reflect only variation within these synthetic records, with shared language and prompts held fixed.
- [Operating points](operating-points.csv) give wrong decisions divided by issued decisions for the first attainable coverage at or above each target. Ties enter together. Existing reviews remain deferred. The area column is a right-endpoint sum up to each system's maximum coverage. Avoid comparing areas across different maximum coverages.
- Direct judges rank by chosen-label probability. The split judge uses the weaker of its two chosen probabilities. Hybrids rank by the four-way 30B judge's probability of the proposed class. This ranking requires a separate model call. Scores are uncalibrated, tied thresholds may skip coverage levels and risk need not decrease monotonically.

![Selective risk versus coverage for direct judges and extraction pipelines. The two panels use different vertical scales.](risk-coverage.png)

## Generation audit

| Model | Value errors | Definite content issues | Format only | Content and format | Unresolved only |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 1.7B | 292 | 323 | 66 | 215 | 2 |
| Qwen3 4B | 91 | 92 | 69 | 55 | 0 |
| Qwen3 30B | 2 | 2 | 76 | 0 | 0 |

Each row describes 405 generated explanations. Definite content issues include wrong direction or magnitude, explicitly inconsistent units, or a substantive reason supplied for an empty log. Value issues and the “content and format” column are subsets of content. Missing unit markers, noncanonical unit strings, literal empty placeholders and nonverbatim copying are presentation flags. Normalized metric variants are allowed. A reason-copy mismatch outside known aliases on a nonempty log or an unparsed output needs review. If a separate definite error exists the item stays in the content count. These operational definitions cannot settle general semantic correctness. The audit was designed after inspecting responses.

The 30B model wrote 9.9% instead of 10% and 5.9% instead of 6%. It used a literal NONE placeholder on 76 of 81 blank logs. See [individual audits](generation-items.csv) and [summary counts](generation-summary.csv) for the distinction. The earlier audit in the root results folder counts unit omissions differently. Do not pool the two protocols.

## Two-person annotation

~~~sh
python3 -B supplement/human.py make ../review-round-1
python3 -B supplement/human.py score ../review-A.csv ../review-B.csv
~~~

The first command creates separate offline HTML files. Give each person just one file. Both receive the same 90 distinct records, with different identifiers and orders. Ten examples come from each of the six controlled strata and each of the three generators. Seed 609641 fixes the sample. Keep the two CSVs private. The second command requires complete exports and prints raw agreement and unweighted Cohen's kappa for content and presentation in the combined and task-specific samples. A null kappa means chance agreement is one. An R response is an explicit category. Compare original judgments before adjudication. Different input orders cannot guarantee independence. Reviewers must work separately. These stratified responses cannot estimate production prevalence.

## Rerun the larger models

Use the [reference MLX environment](../docs/REPRODUCE.md) on Apple silicon and work in a fresh copy as shown. Downloaded weights are excluded. See [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit/tree/e9675aa3ca5f900ccef55267914466d55ab325fa), [Qwen2.5-Coder-32B-Instruct](https://huggingface.co/lmstudio-community/Qwen2.5-Coder-32B-Instruct-MLX-4bit/tree/96572f69fd88e9c29dd10cd3c6755dd7b30d73d9) and [local fingerprints](CHECKPOINTS.sha256). Both use MLX conversions. The reference machine used a preinstalled 32B checkpoint whose four weight shards match the named revision. Model cards describe model terms.

~~~sh
hf download mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --revision e9675aa3ca5f900ccef55267914466d55ab325fa --local-dir models/qwen30
hf download lmstudio-community/Qwen2.5-Coder-32B-Instruct-MLX-4bit --revision 96572f69fd88e9c29dd10cd3c6755dd7b30d73d9 --local-dir models/coder32
(cd models && shasum -a 256 -c ../supplement/CHECKPOINTS.sha256)
mkdir ../ratelens-large-run
cp -R data src results ../ratelens-large-run/
mkdir ../ratelens-large-run/supplement
cp supplement/*.py supplement/review-template.html ../ratelens-large-run/supplement/
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
s=../ratelens-large-run/supplement
python -B "$s/inference.py" coder32 models/coder32 judge
python -B "$s/inference.py" qwen30 models/qwen30 explain extract judge
python -B "$s/binary.py" models/qwen30
python -B "$s/analyze.py"
~~~

Greedy generation uses seed 731, batch 32 and prefill 16, with 56 tokens for generation and 36 for extraction. Judges use batches of eight and evaluate the last unpadded position. The stored SHA-256 covers the UTF-8 user message before chat formatting and the fixed assistant prefix. The runners resume completed IDs in the same destination. Never mix different model revisions, settings or prompt versions there.

Original material follows the [root licensing and citation terms](../README.md#license-and-attribution).
