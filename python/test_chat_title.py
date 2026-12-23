import json, pathlib, unittest
from chat_title import title, scores

CASES = json.loads((pathlib.Path(__file__).parent.parent / "model" / "fixtures.json").read_text())


class Parity(unittest.TestCase):
    def test_matches_the_int8_model_in_pytorch(self):
        for c in CASES:
            self.assertEqual(title(c["text"], c["images"]), c["title"], c["text"])
            self.assertEqual(len(scores(c["text"], c["images"])), len(c["scores"]))
            for s, want in zip(scores(c["text"], c["images"]), c["scores"]):
                self.assertAlmostEqual(s, want, delta=2e-3)


if __name__ == "__main__":
    unittest.main()
