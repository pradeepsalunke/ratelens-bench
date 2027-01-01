# Matched hotel explanations

Can a verifier check the same facts when the wording changes? Each of 211 synthetic hotel notes has a template counterpart. We checked each wording against the original log and one edited log. The denominator is 422 checks for each wording, grouped into 211 pairs.

## Reproduce the comparison

Run this command from the repository root with Python 3.9 or later. The replay uses the standard library and the saved responses. It needs no keys, network access or model weights.

~~~sh
python3 -B transfer/replay.py
~~~

| Qwen3-30B-A3B extraction with signed checks | Correct | Wrong | Deferred | Exact accuracy |
|---|---:|---:|---:|---:|
| Templates, with or without the boundary rule | 333 | 13 | 76 | 78.9% |
| Model prose, without the rule | 253 | 15 | 154 | 60.0% |
| Model prose, with the rule | 232 | 20 | 170 | 55.0% |

Exact accuracy divides correct verdicts by all 422 checks, including deferrals. With the rule in place, switching to prose produced 94 more deferrals and seven more wrong verdicts in total. On prose alone, adding the rule introduced nine false acceptances. The script prints those case IDs. This exploratory comparison changes both vocabulary and syntax. It cannot isolate either effect or estimate error rates at operating hotels.

## Follow a note from screening to scoring

1. [screening.jsonl](screening.jsonl) contains all 450 original model outputs, fact cards, writer prompts and AI screening decisions in generation batches. The field `flag` gives the saved decision. Of 285 passes, 74 have two drivers. The other 211 enter the matched comparison. The 165 exclusions concern extra details (extra, 93), unclear causal links (link, 30), the metric (metric, 18), the change (quantity, 12) or the event (event, 12).
2. [pairs.jsonl](pairs.jsonl) contains both wordings, the two logs, the template form and saved extraction responses with prompt hashes. Join on id. The writer codes qwen, a3b and smol mean Qwen3-4B, Qwen3-30B-A3B and SmolLM2-1.7B. Requested styles were ordinary, reason first (lead), qualified attribution (hedge), two sentences (split) and two drivers (two). Requested style can differ from the output. The template generator uses a shuffle with seed 1104 followed by rotation through forms 0 to 5.
3. [verdicts.csv](verdicts.csv) contains two rows per id. Role source selects the original log and other selects the edit. Provisional reference labels come from the supplied facts and edits, conditional on the screen having accepted a faithful note. S means supported, N a number error, U a reason error, B both errors and R deferral. An edit changes the amount, direction, event category, logged presence or event state. A screening mistake can invalidate both reference labels. The two human reviewers audited a sample of screening decisions. They did not assign the 422 labels.
4. [replay.py](replay.py) selects eligible cases from saved decisions, reconstructs templates and labels, checks prompt hashes, reruns the original parser and verification rules on saved extractions and compares every recomputed verdict with the CSV. It tallies the saved direct judgments without calling a model or recreating the original screen.

Columns ending in six use the six-form parser. The 4b and 30b columns use Qwen3 extractions. The rule suffix adds the reason boundary check. The local direct judge is Qwen3-30B-A3B. The hosted columns use gpt-5.4-2026-03-05, claude-opus-5-5 and gemini-4-neon, each with low reasoning and a limit of 1,024 output tokens on the 422 prose checks. Hosted judges did not score the matched templates. The 810 controlled test claims in the earlier benchmark are a different set.

## Scope and reuse

The local methods were frozen at [v1.1.0](https://github.com/pradeepsalunke/ratelens-bench/tree/v1.1.0) before note generation. We added the template comparison after screening, during inference. This release covers the matched study and its main screening pool. The separate follow-up probe, private human responses, model weights and raw provider logs are outside this release. For a new evaluation, supply only the selected text and log to the model. Keep the reference, screening flags, edit names, paired wording and saved answers out of its inputs.

Please cite [RateLens-Bench v1.2.0](../HOW_TO_CITE.bib) and identify the matched subset and the scoring rule. Original data and text use [CC BY 4.0](../LICENSE-DATA.txt). Code uses the [MIT license](../LICENSE).
