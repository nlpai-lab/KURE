"""Both Korean leaderboards require a complete MLDR dev/test pair."""
from pathlib import Path
import runpy
import unittest


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.cells = {}
        for kind in ("dense", "sparse"):
            script = Path(__file__).parent / kind / "make_leaderboard_mteb_kor.py"
            self.cells[kind] = runpy.run_path(str(script))["cell"]
        self.dev = [{"hf_subset": "ko", "ndcg_at_10": 0.8}]
        self.test = [{"hf_subset": "ko", "ndcg_at_10": 0.2}]

    def test_partial_mldr_is_not_a_complete_task(self):
        for kind, cell in self.cells.items():
            for splits in ({"dev": self.dev}, {"test": self.test},
                           {"dev": self.dev, "test": [{"hf_subset": "ko"}]},
                           {"dev": self.dev, "test": [{"hf_subset": "en", "ndcg_at_10": 0.4}]}):
                with self.subTest(kind=kind, splits=splits):
                    self.assertIsNone(cell(splits, "MultiLongDocRetrieval", ["ndcg_at_10"]))

    def test_mldr_pair_and_other_single_split_task(self):
        for kind, cell in self.cells.items():
            with self.subTest(kind=kind):
                self.assertEqual(cell({"dev": self.dev, "test": self.test},
                                      "MultiLongDocRetrieval", ["ndcg_at_10"]), [0.5])
                self.assertEqual(cell({"dev": self.dev}, "MIRACLRetrieval", ["ndcg_at_10"]), [0.8])
