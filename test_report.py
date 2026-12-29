"""Check the public aggregate files without opening source records."""
import json
from pathlib import Path
import unittest
from xml.etree import ElementTree


class Report(unittest.TestCase):
    def test_aggregate_consistency(self):
        root = Path(__file__).parent
        report = json.loads((root / "results.json").read_text())
        self.assertTrue(ElementTree.parse(root / "figure.svg").getroot().tag.endswith("}svg"))
        details = json.loads((root / "diagnostics.json").read_text())
        for groups in details.values():
            self.assertEqual(len(groups), 10)
            self.assertEqual(sum(g["n"] for g in groups), report["holdout"])
            counts = sum(round(g["n"] * g["observed"]) for g in groups)
            self.assertEqual(counts, report["test_declines"])
            means = [g["predicted"] for g in groups]
            self.assertEqual(means, sorted(means))
