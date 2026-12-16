"""Integrity, independent numerical checks, blind prompts, and verifier regression tests."""

import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_models import MODELS, jobs, read
from verify import check_reason, extraction, grammar, judge, target, verdict

R = {r["id"]: r for r in read(ROOT / "data/records.jsonl")}
C = {r["id"]: r for r in read(ROOT / "data/claims.jsonl")}
L = {r["id"]: r for r in read(ROOT / "data/labels.jsonl")}


class DataTest(unittest.TestCase):
    def test_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for s in ["src", "data"]:
                (d / s).mkdir()
            for name in ["create_data.py"]:
                shutil.copy(ROOT / "src" / name, d / "src" / name)
                subprocess.run(
                    [sys.executable, "-B", str(d / "src" / name)],
                    check=True,
                    capture_output=True,
                )
            for f in (ROOT / "data").glob("*.jsonl"):
                self.assertEqual(f.read_bytes(), (d / "data" / f.name).read_bytes())

    def test_design(self):
        self.assertEqual(len(R), 450)
        self.assertEqual(len(C), 900)
        self.assertEqual(C.keys(), L.keys())
        self.assertEqual(
            Counter(r["split"] for r in R.values()), {"test": 405, "dev": 45}
        )
        cells = Counter()
        edits = Counter()
        pairs = defaultdict(list)
        for uid, c in C.items():
            r = R[c["record"]]
            y = L[uid]
            pairs[r["id"]].append(y["label"])
            if r["industry"] == "hotel" and y["label"] == "S":
                cells[r["metric"], y["design_reason"], r["split"]] += 1
            if r["split"] == "test":
                edits[y["edit"]] += 1
        self.assertEqual(Counter(cells.values()), {7: 45, 1: 45})
        self.assertEqual(
            edits,
            {
                "clean": 405,
                "amount": 81,
                "direction": 81,
                "different_reason": 81,
                "unsupported": 81,
                "reversal": 81,
            },
        )
        self.assertEqual(len(pairs), 450)
        for pair in pairs.values():
            self.assertIn(sorted(pair), [["N", "S"], ["S", "U"]])

    def test_numeric_labels_independently(self):
        # Reconstruct all six forms with exact fractions, without the released parser.
        for uid, c in C.items():
            r = R[c["record"]]
            text = c["text"].lower()
            change = (
                text.split(" due to ")[0]
                .split(" driven by ")[0]
                .split(" because of ")[0]
            )
            (value,) = re.findall(r"\d+", change)
            unit = (
                "USD"
                if "$" in change
                else "pp"
                if "percentage point" in change
                else "percent"
                if "%" in change
                else "count"
            )
            self.assertEqual(unit, r["unit"])
            up = bool(re.search(r"\b(rose|increased|climbed|up|rise|higher)\b", change))
            down = bool(
                re.search(r"\b(fell|decreased|dropped|down|fall|lower)\b", change)
            )
            self.assertNotEqual(up, down)
            expected = r["after"] - r["before"]
            if unit == "percent":
                expected = Fraction(100 * expected, r["before"])
            self.assertEqual(int(value) != abs(expected), L[uid]["edit"] == "amount")
            self.assertEqual(up != (expected > 0), L[uid]["edit"] == "direction")
            self.assertEqual(r["metric"].lower() in change, True)
            if L[uid]["phrase"]:
                self.assertTrue(text.endswith(L[uid]["phrase"] + "."))
            self.assertEqual(
                r["reason"] is None and bool(L[uid]["phrase"]),
                L[uid]["edit"] == "unsupported",
            )

    def test_new_reversal_phrases(self):
        dev = {L[i]["phrase"] for i, c in C.items() if R[c["record"]]["split"] == "dev"}
        hotel = [
            L[i]["phrase"]
            for i, c in C.items()
            if R[c["record"]]["split"] == "test"
            and R[c["record"]]["industry"] == "hotel"
            and L[i]["edit"] == "reversal"
        ]
        self.assertEqual(len(hotel), 63)
        self.assertEqual(len(set(hotel) - dev), 62)
        self.assertEqual(set(hotel) & dev, {"a festival cancellation"})

    def test_prompt_provenance(self):
        for role in ["judge", "explain", "extract", "choice", "few"]:
            expected = dict(jobs("judge" if role == "choice" else role))
            self.assertEqual(len(expected), 405 if role == "explain" else 810)
            for model in MODELS:
                rows = read(ROOT / "results" / f"{model}-{role}.jsonl")
                self.assertEqual(len(rows), len(expected))
                self.assertEqual({r["id"] for r in rows}, expected.keys())
                for row in rows:
                    uid = row["id"]
                    prompt = expected[uid]
                    self.assertNotIn(uid, prompt)
                    self.assertEqual(
                        row["prompt_sha256"],
                        hashlib.sha256(prompt.encode()).hexdigest(),
                    )
                    if role == "extract":
                        self.assertNotIn("logged reason:", prompt)
                    if role in ("choice", "few"):
                        probs = row["probabilities"]
                        self.assertEqual(set(probs), set("SNUBR"))
                        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)
                        self.assertEqual(row["output"], max(probs, key=probs.get))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for s in ["src", "data", "results"]:
                shutil.copytree(ROOT / s, d / s)
            for name in (d / "results").glob("*.csv"):
                name.unlink()
            subprocess.run(
                [sys.executable, "-B", str(d / "src" / "evaluate.py")],
                check=True,
                capture_output=True,
            )
            for f in (ROOT / "results").glob("*.csv"):
                self.assertEqual(
                    f.read_bytes(), (d / "results" / f.name).read_bytes(), f.name
                )


class VerifierTest(unittest.TestCase):
    r = {
        "before": 150,
        "after": 135,
        "unit": "USD",
        "metric": "Room rate",
        "reason": "weaker demand",
        "state": -1,
        "category": "demand",
    }

    def test_direction(self):
        self.assertEqual(target(dict(self.r, unit="percent")), -10)
        self.assertEqual(target(dict(self.r, unit="pp")), -15)
        f = grammar("Room rate fell by $15 because of stronger demand.", self.r)
        self.assertEqual(verdict(f, self.r, False), "S")
        self.assertEqual(verdict(f, self.r, True), "U")
        self.assertEqual(verdict(("up", "15", "USD", "stronger demand"), self.r), "B")
        self.assertEqual(verdict(("down", "15", "percent", ""), self.r), "N")
        self.assertIsNone(check_reason("demand", self.r, True))
        self.assertIsNone(check_reason("possibly weaker demand", self.r, True))
        self.assertFalse(check_reason("weaker demand", dict(self.r, reason=None)))

    def test_response_handling(self):
        self.assertEqual(judge("S supported"), "R")
        self.assertEqual(judge("U."), "U")
        self.assertIsNone(
            extraction("down|15|USD|a new policy", "Room rate fell by $15.")
        )
        self.assertEqual(verdict(None, self.r), "R")
        self.assertEqual(verdict(("up", "NaN", "USD", ""), self.r), "R")

    def test_frozen_source(self):
        self.assertEqual(
            hashlib.sha256((ROOT / "src" / "verify.py").read_bytes()).hexdigest(),
            "9ff1d585c7c644c0ed6e9f988a2179385d8ba7b7c663e5358cc86735aad0f504",
        )


if __name__ == "__main__":
    unittest.main()
