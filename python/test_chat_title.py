import fractions, json, pathlib, unittest
from chat_title import title, scores

CASES = json.loads((pathlib.Path(__file__).parent.parent / "model" / "fixtures.json").read_text())


class Parity(unittest.TestCase):
    def test_matches_the_int8_model_in_pytorch(self):
        for c in CASES:
            self.assertEqual(title(c["text"], c["images"]), c["title"], c["text"])
            self.assertEqual(len(scores(c["text"], c["images"])), len(c["scores"]))
            for s, want in zip(scores(c["text"], c["images"]), c["scores"]):
                self.assertAlmostEqual(s, want, delta=2e-3)

    def test_keeps_to_a_max_and_a_min_length(self):
        for c in CASES:
            for s in c["settings"]:
                lengths = {k: v for k, v in s.items() if k != "title"}
                got = title(c["text"], c["images"], **lengths)
                self.assertEqual(got, s["title"], (c["text"], lengths))
                self.assertLessEqual(len(got), s.get("max_length", float("inf")))
            for none in (None, 1000, float("inf")):
                self.assertEqual(title(c["text"], c["images"], max_length=none), c["title"])

    def test_takes_a_lone_image_or_none_with_a_max_length(self):
        image = "Billing\nPayment failed\nYour card was declined."
        self.assertEqual(title("[Image #1]", image, max_length=12), title("[Image #1]", [image], max_length=12))
        self.assertEqual(title("fix the build", None, max_length=6), "Build")
        self.assertEqual(title("fix the build", max_length=6.9), "Build")
        self.assertEqual(title("fix the build", max_length=fractions.Fraction(13, 2)), "Build")

    def test_a_min_length_no_title_reaches_gives_the_longest_one(self):
        self.assertEqual(title("fix the build", min_length=100), "Fix the build")
        self.assertEqual(title("fix the build", min_length=100, max_length=9), "Fix build")
        self.assertEqual(title("  ...  ", min_length=5), "")

    def test_names_a_chat_by_its_files_only_when_nothing_else_can(self):
        self.assertEqual(title("", files=["", "orders.csv"]), "orders.csv")
        self.assertEqual(title("fix the build", files=["orders.csv"]), "Fix the build")

    def test_names_bare_sql_and_hides_secrets(self):
        self.assertEqual(title("SELECT country, SUM(amount) FROM payments GROUP BY country"), "SUM(amount) FROM payments BY country")
        self.assertNotIn("hunter2", title("use postgres://admin:hunter2@db.example.com/orders to connect"))

    def test_refuses_a_length_that_is_not_one(self):
        with self.assertRaises(ValueError): title("fix the build", min_length=-1)
        with self.assertRaises(TypeError): title("fix the build", min_length="5")
        for bad in (float("nan"), -1, float("-inf")):
            with self.assertRaises(ValueError): title("fix the build", max_length=bad)
        for bad in ("24", True, [24]):
            with self.assertRaises(TypeError): title("fix the build", max_length=bad)
        with self.assertRaises(TypeError): title("  ...  ", max_length="24")


if __name__ == "__main__":
    unittest.main()
