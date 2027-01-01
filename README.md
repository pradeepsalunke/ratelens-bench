# RateLens-Bench

**Can a model get the number right and the reason backwards?** This benchmark tests business explanations against a numerical change and a logged reason.

> A hotel raises its room rate from $177 to $208. Its pricing log says bookings are coming in faster. An explanation says “Room rate rose by $31 because of a slower pace of reservations.” The amount checks out. The reason reverses the evidence.

The dataset contains **450 synthetic records** and 900 paired statements. Hotels account for 360 records across five metrics and nine reason families. Retail, finance and transportation add 90 exploratory records. A separate set of **810 model-generated explanations** lets researchers study errors that were never injected.

## Version 1.2.0 · Matched hotel explanations

On the same 211 facts, the local 30B verifier with the boundary rule got **333/422 (78.9%)** correct on templates and **232/422 (55.0%)** on model-written prose. Deferrals counted as misses. The difference comprises 94 more deferrals and seven more wrong answers.

The [matched comparison](transfer/README.md) includes all 450 main screening decisions, 211 pairs of notes and templates, the original and edited logs, saved extractions and 422 rows of local and hosted predictions. The labels depend on an AI screen. Two people audited a sample of that screen. Individual human responses remain private.

Run the replay offline from the repository root with Python 3.9 or later.

~~~sh
python3 -B transfer/replay.py
~~~

[Screen decisions](transfer/screening.jsonl) · [Text pairs and logs](transfer/pairs.jsonl) · [Verdicts](transfer/verdicts.csv) · [How to cite](#how-to-cite)

## Version 1.1.0 · Larger models and error analysis

The [updated evaluation](supplement/README.md) preserves the original test set. It includes two judges given the same coded inputs as the rules, a 30B generator and extractor, [precision and recall](supplement/classes.csv), [risk–coverage curves](supplement/risk-coverage.png) and an [audit of the 87 original false alarms](supplement/false-alarms.csv).

On 810 test statements, 30B extraction with a post-hoc reason boundary check gave **771 exact labels (95.2%)**, seven false alarms on 405 clean claims and 27 reviews. The same extractor without that check scored 85.6%. A control programmed for all six known sentence forms scored 97.4%, the best result here. The templates make this an easier problem than verifying unrestricted prose.

Run `python3 -B -m unittest discover -s supplement -v` and `python3 -B supplement/analyze.py` for the new tables. The historical results below use the original v1.0.0 protocol. The supplementary audit separates presentation failures from observable factual errors.

## Start here

~~~sh
python3 -B -m unittest discover -s tests -v
python3 -B src/evaluate.py
~~~

Python 3.9+ can recompute the results offline from the saved responses. No model download or API key is required for replay.

- [Records](data/records.jsonl) · [Statements](data/claims.jsonl) · [Labels](data/labels.jsonl)
- [Protocol and definitions](docs/PROTOCOL.md) · [Rerun models](docs/REPRODUCE.md) · [Blinded review instructions](docs/REVIEW.md)
- [Predictions](results/predictions.csv) · [Scores by industry](results/summary.csv) · [Scores by edit](results/by-edit.csv) · [Reversals](results/reversals.csv) · [Generator audit](results/generator-summary.csv)

## What changed when the verifier checked direction?

On 62 hotel reversals with phrases absent from development, Qwen extraction plus topic matching accepted 51 false explanations. Adding a check for whether the event increased, decreased, occurred or was withdrawn brought that count to **zero**. The signed version gave 37 exact diagnoses, flagged four extra numerical issues and sent 21 cases to review. One additional hotel reversal used a phrase seen in development and is excluded from that subset.

The signed Qwen hybrid made 87 false alarms on 405 clean statements. This matters for anyone considering automatic rejection. The benchmark is designed for research on verification and review.

## Original verification results

Each of 405 test records has one supported statement and one controlled error. There are 81 each of wrong magnitude, wrong direction, different reason, unsupported reason and reversed reason. The remaining 45 records are for development. Review counts as an exact-label miss.

| Method | Exact / 810 | Review | Edited accepted / 405 | Both in pair correct / 405 |
| --- | ---: | ---: | ---: | ---: |
| Grammar, topic only | 375 | 395 | 40 | 167 |
| Grammar, signed | 405 | 405 | 0 | 197 |
| Qwen direct judge, strict | 138 | 620 | 52 | 0 |
| Qwen direct judge, forced choice | 405 | 0 | 405 | 0 |
| Qwen direct judge, three examples | 300 | 19 | 152 | 0 |
| Qwen extraction, topic only | 610 | 35 | 69 | 218 |
| **Qwen extraction, signed** | **662** | **53** | **0** | **269** |
| SmolLM2 direct judge, strict | 0 | 810 | 0 | 0 |
| SmolLM2 direct judge, forced choice | 405 | 0 | 405 | 0 |
| SmolLM2 direct judge, three examples | 146 | 381 | 110 | 0 |
| SmolLM2 extraction, topic only | 371 | 125 | 39 | 103 |
| SmolLM2 extraction, signed | 374 | 179 | 1 | 119 |

Both zero-example forced judges always selected “supported”. Three demonstrations changed the answers but neither model classified both members of any pair correctly. The grammar handles only three of six sentence forms. Hybrid checks consume a coded log category and state, while direct judges see the raw text. This experiment compares specific pipelines under these conditions. It cannot establish a general advantage over direct judging.

## Original generation results

Each model wrote one explanation per test record under a copy-and-compute prompt. A separate automated surface audit scored their outputs. Counts overlap. The second column includes wrong direction or magnitude. Unit errors include omitted currency symbols.

| Generator | Value errors / 405 | Unit errors / 405 | Nonempty cause on blank log / 81 | Any audited issue / 405 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507, 4-bit | 91 (22.5%) | 110 | 0 | 151 |
| SmolLM2-1.7B-Instruct | 292 (72.1%) | 130 | 80 | 336 |

These are synthetic, template-based stress tests. Labels are programmatic. Human review covered a sample. No employer or customer records were used. The benchmark measures agreement with a log. It cannot identify a real-world cause or estimate hotel revenue impact.

## How to cite

Pradeep Salunke (2026). *RateLens-Bench: Checking Numbers and Reasons in Business Explanations*. Dataset and evaluation code, version 1.2.0.

Use [BibTeX](HOW_TO_CITE.bib) or [CITATION.cff](CITATION.cff). Report the split, model revision, prompt condition and handling of reviews. Please cite the model creators separately when using their models.

## License and attribution

© 2026 Pradeep Salunke. Original benchmark data and text are available under [CC BY 4.0](LICENSE-DATA.txt). Give credit, link to [the license](https://creativecommons.org/licenses/by/4.0/) and indicate any changes. Original evaluation and replay code is available under [MIT](LICENSE). These grants apply to rights held by the contributor. Third-party models and libraries retain their own terms. Model weights are excluded. [Model sources and acknowledgments](docs/REPRODUCE.md#model-provenance).
