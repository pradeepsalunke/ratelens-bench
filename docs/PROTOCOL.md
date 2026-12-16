# Protocol and data dictionary

## What the benchmark measures

Each synthetic record describes a numerical change and, sometimes, one logged reason. The test asks whether an explanation agrees with that record. A logged reason is an assertion to check against. It cannot establish what caused a real price or demand change. The sign of a reason such as a competitor price cut is independent of the sign of the metric. A hotel might raise its rate even when a competitor lowers its rate.

These are controlled English examples. They contain no employer, guest, property or client records. Some combinations are deliberately artificial. No human reviewer has independently validated the labels. The generation templates and rule vocabulary were developed as part of the same project. OpenAI Codex assisted with code, synthetic examples, analysis and writing.

## Files and splits

Read each JSONL file as one UTF-8 JSON object per line. Join by identifier, never by line number.

| File | Keys and fields |
| --- | --- |
| [records](../data/records.jsonl) | `id`, `split` (dev/test), `industry`, `metric`, `before`, `after`, `unit` (change unit), `reason` (log or null), `category`, `state` (coded orientation, +1 or −1) |
| [claims](../data/claims.jsonl) | `id`, `record` (foreign key to record ID), `text` |
| [labels](../data/labels.jsonl) | `id` matches claim ID, `label`, `edit`, `style` (0–5), `design_reason` (sampling cell), `phrase` (intended evidence span in the statement) |
| [predictions](../results/predictions.csv) | One row per test statement, with split attributes, gold and each method's verdict |
| [raw inference](../results/) | Model, task and extension identify the file. Each line contains an ID, user prompt SHA-256 and output. Explanations use record IDs. Judges and extractors use claim IDs. Forced choices also record probabilities normalized over five letters. |

Hotel records cover room rate, bookings, forecast occupancy, cancellations and revenue per available room (RevPAR). Each metric crosses festival, convention, group booking, demand, weather, policy, competitor pricing, booking pace and manager override. Each cell contributes one development record and seven tests. The 45 development records provide 90 statements. The 315 hotel tests provide 630 statements.

Retail, finance and transport add 30 test records each. Their metrics are orders, basket value and conversion rate, revenue, operating costs and profit margin, and fare, reservations and load factor, respectively. They reuse five reason families. Shared wording, repeated phrases and occasional awkward domain combinations limit transfer claims.

A seeded generator (`71321`) assigns each record one supported statement and one single-edit counterpart. The two share a surface form. The six forms use changes such as “rose by”, “increased by”, “climbed by”, “was up”, “a rise of” and “moved higher by”, with matching decreases. The dev split uses only the first style. Amount changes add 1–5 to the magnitude. Sign changes swap the verb. Wrong reasons switch category. Unsupported reasons add an assertion to a blank log, so those records have null reason, category and state. Reversals keep the reason category but change its meaning. Each edit occurs 63 times in hotel tests and 18 times in the other sectors combined.

## Evaluation

Use `S` for fully supported, `N` for a numerical error alone, `U` for a reason error alone, `B` for both and `R` for abstention or an unusable response. Single-edit construction gives 405 S, 162 N and 243 U test labels. The current benchmark does not test recall on gold B examples.

1. **Arithmetic.** Interpret `percent` as 100 × (after − before) / before. USD, count and percentage points (pp) use after − before in the indicated units. Round to two places with decimal half-up. Compare the signed amount and unit. All generated starting values are positive. The metric identity stays fixed.
2. **Grammar.** The frozen parser accepts the first three sentence families. It uses the expected metric and defers on unfamiliar structure. Its coverage is intentionally limited. A parser programmed with all six templates would face an easier task.
3. **Extraction.** Each model sees one sentence and a single unrelated sales example. It returns direction, unsigned magnitude, unit and a verbatim reason span or NONE. The checker rejects nonempty spans absent from the sentence. An omitted span can escape the reason check. The model does not see the record during extraction.
4. **Comparison.** Both pipelines use the same arithmetic and lexical rules. A stated cause with no log, or a known mismatched category, gives a reason error. The plain version compares categories. The signed version also requires the logged state. Unknown categories, ambiguous cues or missing state cues in signed mode prompt review. No asserted reason passes the reason check. The rule file was fixed before generating the new test phrases. Its SHA-256 is `9ff1d585c7c644c0ed6e9f988a2179385d8ba7b7c663e5358cc86735aad0f504`.
5. **Direct judges.** The model receives the public record and statement. Strict output allows only one answer letter plus optional punctuation or whitespace. Other responses go to review. After observing format failures we also scored the highest first-token logit among S/N/U/B/R. A further exploratory condition added one S, one N and one U example from development, in that order. The model sees raw log text while the rule systems have a structured log category and state. Report these information and prompt differences.
6. **Diagnostic.** `oracle_*` uses the gold numerical status and annotated span to isolate the reason rules. These rows are excluded from deployable comparisons. They use privileged information.

Test reversal examples are new records. One hotel reversal phrase, “a festival cancellation”, also occurs in development. The `hotel_new_phrases` subset excludes that overlap and has 62 unique phrases. It does not imply exclusion from model pretraining. The 18 non-hotel reversals reuse five phrases. This workflow is an internal test on synthetic examples, without independent preregistration.

## Reading the results

- [Summary](../results/summary.csv) reports full exact accuracy as `exact / n`. Every review counts as a miss. Coverage is `decisions / n` and selective accuracy is `correct_decisions / decisions` when at least one decision exists. `false_accept` counts edited claims predicted S, `false_alarm` counts clean claims predicted N, U or B, and `detected` counts edited claims with the exact gold label. `complete_pairs` counts records with both statements correct.
- [By edit](../results/by-edit.csv) separates the five edits and clean controls. Complete pairs are undefined within single-edit strata and the stored counts are zero by construction. [Reversals](../results/reversals.csv) reports every predicted label on the reversal subsets.
- [Generator audit](../results/generator-audit.csv) and [summary](../results/generator-summary.csv) evaluate a separate task. Each model receives a record and a copy-and-compute instruction. The judges do not score these sentences. A post-run pattern audit checks direction, magnitude, unit, metric and normalized reason copying. Value error is the union of direction and magnitude errors. A bare number is count, so a missing dollar sign counts as a unit error. Error types overlap. `any_error` includes units, metric and reason matching. Unparsed fields are blank and unparsed cases are counted separately.
- The audit normalizes case, leading articles, some metric variants, “confirmed convention” and a few group-booking variants. “NONE” and “no logged reason” are treated as empty. For example, 40 Qwen responses on blank logs included a literal NONE placeholder. Those are formatting failures even though the audit does not count them as invented causes. A copy mismatch can involve a paraphrase. These automated counts do not estimate spontaneous hallucination rates in use.

The public tables are descriptive. Do not treat paired statements as independent samples or infer business impact from the scores. A stronger follow-up would use permissioned unseen properties, additional templates, stronger judge prompts, mixed-error examples and blinded adjudication.
