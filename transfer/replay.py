"""Replay the matched comparison on CPU from saved text and model responses."""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'supplement'))
from inference import old, digest, judge_prompt
from analyze import template_control, boundary
from verify import extraction, target, verdict
from create_data import sentence


def require(test, message):
    if not test:
        raise ValueError(message)


def index(rows, key):
    data = {}
    for row in rows:
        k = key(row)
        require(k not in data, f"Duplicate key {k}")
        data[k] = row
    return data


def json_rows(name):
    data = (HERE / name).read_text(encoding='utf8')
    return index(map(json.loads, data.splitlines()), lambda row: row['id'])


def inputs():
    notes = json_rows("screening.jsonl")
    pairs = json_rows("pairs.jsonl")
    with (HERE / "verdicts.csv").open(encoding="utf8", newline="") as f:
        cases = index(csv.DictReader(f), lambda row: (row['id'], row['role']))
    counts = Counter(n['flag'] for n in notes.values())
    require(counts == {'pass':285, 'extra':93, 'link':30, 'metric':18, 'quantity':12, 'event':12},
            "Screen decisions differ from the main panel")
    eligible = [k for k, n in notes.items() if n['flag']=='pass' and n['style']!='two']
    random.Random(1104).shuffle(eligible)
    require(len(eligible)==211 and set(eligible)==set(pairs), "Eligible notes do not match")
    require(set(cases)=={(k, role) for k in eligible for role in ('source','other')},
            "Each note needs both logs")
    for i, k in enumerate(eligible):
        n, p = notes[k], pairs[k]
        src, alt = n['source'], n['other']
        require(all(p[key]==n[key] for key in ('writer', 'edit', 'style', 'source', 'other'))
                and p['prose']==n['text'], f"Fact or text mismatch for {k}")
        value = target(src)
        txt = sentence(src['metric'], int(abs(value)), 1 if value > 0 else -1,
                       src['unit'], src['reason'], i % 6)
        require(p['template']==txt and p['form']==i%6, f"Template mismatch for {k}")
        same_number = value == target(alt)
        same_event = src['reason'] == alt['reason']
        require(same_number != same_event and src['metric']==alt['metric']
                and src['unit']==alt['unit'], f"Invalid log edit for {k}")
        require(same_event == (n['edit'] in ('amount', 'direction')), f"Edit type for {k}")
        for role, label in [('source','S'), ('other', 'N' if same_event else 'U')]:
            row = cases[k, role]
            require(row['reference']==label, f"Reference mismatch for {k} {role}")
            log = p[role]
            prompt = judge_prompt(log, {'text':p['prose']})
            require(digest(prompt)==row['judge_prompt_sha256'], f"Judge prompt mismatch for {k}")
            computed = {}
            for wording in ['template', 'prose']:
                text = p[wording]
                computed[wording+'_six'] = template_control(text, log)
                for size in (['30b'] if wording=='template' else ['30b','4b']):
                    method = wording+'_'+size
                    item = p[method]
                    require(digest(old.prompt('extract', None, text))==item['prompt_sha256'],
                            f"Prompt mismatch for {k} {method}")
                    ext = extraction(item['output'], text)
                    computed[method] = verdict(ext, log, True)
                    computed[method+'_rule'] = verdict(boundary(text, ext), log, True)
            for key, result in computed.items():
                require(row[key]==result, f"Verdict mismatch for {k} {role} {key}")
            yield {**row, **computed, 'reference':label}


def replay():
    rows = list(inputs())
    require(len(rows)==422, "Expected 422 checks")
    print("211 notes x 2 logs. Exact accuracy counts deferrals as misses.")
    print(f"{'Method':<22} {'Correct':>7} {'Wrong':>7} {'Defer':>7} {'Accuracy':>10}")
    totals = {}
    for method in list(rows[0])[3:-1]:
        require(all(r[method] in set('SNUBR') for r in rows), f"Invalid code for {method}")
        correct = sum(r[method]==r['reference'] for r in rows)
        defer = sum(r[method]=='R' for r in rows)
        wrong = len(rows)-correct-defer
        totals[method] = (correct, wrong, defer)
        print(f"{method:<22} {correct:7} {wrong:7} {defer:7} {correct/len(rows):10.1%}")
    require(totals['template_30b_rule']==(333,13,76)
            and totals['prose_30b_rule']==(232,20,170)
            and totals['prose_30b']==(253,15,154), "Main result changed")
    require(all(r['template_30b']==r['template_30b_rule'] for r in rows),
            "Rule changed at least one template decision")
    new = [r for r in rows if r['reference']!='S' and r['prose_30b_rule']=='S'
           and r['prose_30b']!='S']
    held = sum(r['prose_30b']=='R' for r in new)
    require((len(new),held)==(9,7), "Unexpected new false acceptances")
    require(all(r[m]==r['reference'] for r in new for m in ('gpt','claude','gemini')),
            "Check hosted verdicts on new false acceptances")
    print(f"New false acceptances on prose: {len(new)} ({held} previously deferred).")
    print("IDs:", ', '.join(r['id'] for r in new))


if __name__ == '__main__':
    replay()
