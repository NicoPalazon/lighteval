"""Audit the published decisions with Python's standard library alone."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


class C6Report(unittest.TestCase):
    def test_decisions(self):
        report = json.loads((DOCS / "c6-results.json").read_text())
        table = DOCS / "c6-decisions.csv"
        self.assertEqual(
            hashlib.sha256(table.read_bytes()).hexdigest(), report["decisions_sha256"]
        )
        with table.open(newline="") as file:
            rows = list(csv.DictReader(file))
        keys = [int(row["key"]) for row in rows]
        self.assertEqual(len(rows), 541)
        self.assertEqual(len(set(keys)), report["prompts"])
        self.assertEqual(report["prompts"], 541)
        self.assertEqual(report["instructions"], 834)
        self.assertEqual(report["mismatches"], [])
        self.assertEqual(report["types"], 25)
        self.assertEqual(
            [int(r["key"]) for r in rows if r["token_limit"] == "1"],
            report["token_limit_keys"],
        )
        self.assertEqual(len(report["token_limit_keys"]), 20)
        passes = {}
        for mode in ("strict", "loose"):
            ref = [row[f"EleutherAI_{mode}"] for row in rows]
            self.assertEqual(ref, [row[f"C5-CUDA-run_{mode}"] for row in rows])
            self.assertTrue(all(bits and set(bits) <= {"P", "F"} for bits in ref))
            passes[mode] = ["F" not in bits for bits in ref]
            instructions = [mark == "P" for bits in ref for mark in bits]
            self.assertEqual(len(instructions), report["instructions"])
            for level, values in (("inst", instructions), ("prompt", passes[mode])):
                metric = report["metrics"][f"{level}_level_{mode}_acc"]
                self.assertEqual(
                    (metric["passed"], metric["total"]), (sum(values), len(values))
                )
                self.assertEqual(metric["native"], metric["reference"])
                self.assertEqual(metric["native"], sum(values) / len(values))
        for row in rows:
            self.assertEqual(
                len(row["EleutherAI_strict"]), len(row["EleutherAI_loose"])
            )
        for change, was_pass in (
            ("strict_pass_loose_fail", True),
            ("strict_fail_loose_pass", False),
        ):
            changed = [
                key
                for key, strict, loose in zip(
                    keys, passes["strict"], passes["loose"], strict=True
                )
                if strict == was_pass and strict != loose
            ]
            self.assertEqual(changed, report[change])
        self.assertEqual(report["strict_pass_loose_fail"], [1129])
        self.assertEqual(len(report["strict_fail_loose_pass"]), 14)


if __name__ == "__main__":
    unittest.main()
