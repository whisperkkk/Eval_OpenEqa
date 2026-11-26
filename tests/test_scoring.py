import unittest

from openeqa_eval.scoring import (
    aggregate,
    build_judge_prompt,
    mean_score,
    parse_score,
    score_to_100,
    truncate_prediction,
)


class ParseScoreTest(unittest.TestCase):
    def test_bare_integer(self):
        self.assertEqual(parse_score("5"), 5)

    def test_tagged_integer(self):
        self.assertEqual(parse_score("Your mark: 4"), 4)

    def test_tag_in_the_middle(self):
        self.assertEqual(parse_score("Let me think.\nYour mark: 3\nThat is my answer."), 3)

    def test_trailing_period(self):
        self.assertEqual(parse_score("Your mark: 5."), 5)

    def test_no_mark_raises(self):
        # A judge that stops emitting marks must not be read as "score 0".
        with self.assertRaises(ValueError):
            parse_score("I cannot evaluate this.")


class TruncateTest(unittest.TestCase):
    def test_drops_text_after_last_period(self):
        self.assertEqual(truncate_prediction("It is red. The chair is red."), "It is red. The chair is red.")

    def test_keeps_sentence_up_to_last_period(self):
        self.assertEqual(truncate_prediction("A red chair. Extra remarks without period"), "A red chair.")

    def test_trailing_period_untouched(self):
        self.assertEqual(truncate_prediction("A red chair."), "A red chair.")

    def test_no_period_untouched(self):
        self.assertEqual(truncate_prediction("a red chair"), "a red chair")

    def test_empty(self):
        self.assertEqual(truncate_prediction(""), "")


class ScaleTest(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(score_to_100([1, 3, 5]), [0.0, 50.0, 100.0])

    def test_clipping(self):
        self.assertEqual(score_to_100([0, 6]), [0.0, 100.0])

    def test_mean(self):
        self.assertAlmostEqual(mean_score([1, 3, 5]), 50.0)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            mean_score([])


class AggregateTest(unittest.TestCase):
    def test_overall_and_categories(self):
        summary = aggregate(
            {"a": 5, "b": 1, "c": 3},
            {"a": "object recognition", "b": "object recognition", "c": "world knowledge"},
        )
        self.assertEqual(summary["n"], 3)
        self.assertAlmostEqual(summary["llm_match"], 50.0)
        self.assertAlmostEqual(summary["by_category"]["object recognition"]["llm_match"], 50.0)
        self.assertEqual(summary["by_category"]["object recognition"]["n"], 2)
        self.assertAlmostEqual(summary["by_category"]["world knowledge"]["llm_match"], 50.0)

    def test_unknown_category(self):
        summary = aggregate({"a": 5}, {})
        self.assertIn("unknown", summary["by_category"])


class JudgePromptTest(unittest.TestCase):
    def test_extra_answers_rendered(self):
        prompt = build_judge_prompt(
            "Q: {question}\nA: {answer}\nE: {extra_answers}\nR: {prediction}",
            question="What color?",
            answer="red",
            prediction="dark red",
            extra_answers=("crimson",),
        )
        self.assertIn("E: ['crimson']", prompt)

    def test_missing_extra_answers(self):
        prompt = build_judge_prompt(
            "Q: {question}\nE: {extra_answers}\nR: {prediction}",
            question="q",
            answer="a",
            prediction="p",
        )
        self.assertIn("E: []", prompt)


if __name__ == "__main__":
    unittest.main()
