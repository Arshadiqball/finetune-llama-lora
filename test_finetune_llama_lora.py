import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune_llama_lora as m
class T(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(m.config(8, 16, "data/train.jsonl", 0.0002)["alpha"], 16)
    def test_rank(self):
        with self.assertRaises(ValueError):
            m.config(32, 32, "data/train.jsonl", 0.0002)
    def test_path(self):
        with self.assertRaises(ValueError):
            m.config(8, 16, "../train.jsonl", 0.0002)
