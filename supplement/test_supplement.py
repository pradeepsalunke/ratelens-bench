"""Run with python3 -B -m unittest discover -s supplement -v."""

import collections
import itertools
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import analyze as a
import human as h
from inference import prompts


class Study(unittest.TestCase):
    def test_judge_inputs(self):
        pairs = dict(prompts("judge"))
        self.assertEqual(len(pairs), 810)
        r = a.index(a.rows(a.BASE / "data/records.jsonl"))
        c = a.index(a.rows(a.BASE / "data/claims.jsonl"))
        for i, msg in pairs.items():
            log = r[c[i]["record"]]
            self.assertEqual(log["split"], "test")
            self.assertIn("category: " + (log["category"] or "NONE"), msg)
            self.assertIn(
                "state: " + (format(log["state"], "+d") if log["state"] else "NONE"),
                msg,
            )
            self.assertIn(c[i]["text"], msg)
            self.assertNotIn(i, msg)
            self.assertNotIn(c[i]["record"], msg)

    def test_strict_roles(self):
        for model in ["coder32", "qwen30"]:
            r = a.valid(model, "judge")
            self.assertEqual(len(r), 810)
            for x in r.values():
                self.assertEqual(set(x["output"]), {"verdict"})
        self.assertEqual(len(a.valid("qwen30", "extract")), 810)
        self.assertEqual(len(a.valid("qwen30", "explain")), 405)

    def test_false_alarms(self):
        a1 = a.csvrows(a.HERE / "false-alarms.csv")
        self.assertEqual(len(set(x["id"] for x in a1)), 87)
        self.assertEqual(
            [
                sum(int(x[k]) for x in a1)
                for k in [
                    "spurious_cause",
                    "wrong_unit",
                    "wrong_direction",
                    "wrong_magnitude",
                ]
            ],
            [75, 13, 2, 0],
        )
        self.assertEqual(
            sum(x["spurious_cause"] == x["wrong_unit"] == "1" for x in a1), 3
        )
        self.assertEqual(sum(x["qwen_guard"] == "S" for x in a1), 72)

    def test_guard(self):
        self.assertEqual(
            a.boundary("Revenue rose by $9.", ("up", "9", "USD", "rose"))[-1], ""
        )
        self.assertIsNone(
            a.boundary(
                "Revenue rose by $9 due to a new policy.", ("up", "9", "USD", "")
            )
        )
        self.assertIsNone(
            a.boundary(
                "Revenue rose by $9 due to a new policy.", ("up", "9", "USD", "rose")
            )
        )
        self.assertEqual(
            a.boundary(
                "Revenue rose by $9 due to a new policy.",
                ("up", "9", "USD", "new policy"),
            )[-1],
            "new policy",
        )

    def test_content_format(self):
        r = {
            "before": 6,
            "after": 8,
            "reason": None,
            "metric": "Revenue",
            "unit": "USD",
        }
        self.assertEqual(a.generator(r, "Revenue rose by $2.")["outcome"], "pass")
        self.assertEqual(a.generator(r, "Revenue rose by 2.")["outcome"], "format_only")
        self.assertEqual(
            a.generator(r, "Revenue rose by $2 because of NONE.")["outcome"],
            "format_only",
        )
        self.assertEqual(
            a.generator(r, "Revenue fell by $2.")["outcome"], "content_only"
        )
        self.assertEqual(
            a.generator(r, "Revenue rose by 2%.")["outcome"], "content_only"
        )
        self.assertEqual(
            a.generator(r, "Revenue fell by 2.")["outcome"], "content_and_format"
        )
        self.assertEqual(
            a.generator(r, "Revenue rose by $2 because of a local event.")["outcome"],
            "content_only",
        )
        self.assertEqual(a.generator(r, "No comment.")["outcome"], "review")

    def test_per_class(self):
        pred = a.csvrows(a.HERE / "verdicts.csv")
        scores = a.csvrows(a.HERE / "scores.csv")
        cls = a.csvrows(a.HERE / "classes.csv")
        for s in scores:
            if s["scope"] != "all":
                continue
            k = s["method"]
            self.assertEqual(int(s["exact"]), sum(p[k] == p["gold"] for p in pred))
            for v in cls:
                if v["scope"] != "all" or v["method"] != k:
                    continue
                tp = sum(p[k] == p["gold"] == v["label"] for p in pred)
                denom = sum(p[k] == v["label"] for p in pred)
                if denom:
                    self.assertAlmostEqual(tp / denom, float(v["precision"]))
                else:
                    self.assertEqual(v["precision"], "")
                self.assertAlmostEqual(
                    tp / sum(p["gold"] == v["label"] for p in pred), float(v["recall"])
                )

    def test_coverage(self):
        data = a.csvrows(a.HERE / "risk-coverage.csv")
        sums = {
            r["method"]: r
            for r in a.csvrows(a.HERE / "scores.csv")
            if r["scope"] == "all"
        }
        for m, g in itertools.groupby(data, lambda x: x["method"]):
            rr = list(g)
            self.assertTrue(rr)
            for prev, next_ in zip(rr, rr[1:]):
                self.assertGreater(float(next_["coverage"]), float(prev["coverage"]))
                self.assertLess(float(next_["threshold"]), float(prev["threshold"]))
            self.assertAlmostEqual(
                float(rr[-1]["coverage"]), float(sums[m]["coverage"])
            )
            self.assertEqual(
                int(rr[-1]["wrong"]), int(rr[-1]["decisions"]) - int(sums[m]["exact"])
            )

    def test_blinding_and_agreement(self):
        x, y = h.blinded("A"), h.blinded("B")
        self.assertEqual(len(x), 90)
        self.assertEqual(
            {(v[0], v[1]) for v in x.values()}, {(v[0], v[1]) for v in y.values()}
        )
        self.assertNotEqual(list(x.values()), list(y.values()))
        self.assertEqual(
            set(collections.Counter(t[0] for t in x.values()).values()), {10}
        )
        self.assertEqual(
            set(next(iter(x.values()))[2]),
            set("industry metric before after unit reason text".split()),
        )
        self.assertAlmostEqual(
            h.agree([("S", "S"), ("S", "U"), ("U", "U"), ("U", "S")])["kappa"], 0
        )
        self.assertIsNone(h.agree([("S", "S")])["kappa"])
        self.assertAlmostEqual(h.agree([("U", "U"), ("S", "S")])["kappa"], 1)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            for name in ("src", "data", "results", "supplement"):
                shutil.copytree(a.BASE / name, dest / name)
            target = dest / "supplement"
            for path in target.glob("*.csv"):
                path.unlink()
            subprocess.run(
                [sys.executable, "-B", str(target / "analyze.py")],
                capture_output=True,
                check=True,
            )
            for p in a.HERE.glob("*.csv"):
                self.assertEqual(p.read_bytes(), (target / p.name).read_bytes(), p.name)


if __name__ == "__main__":
    unittest.main()
