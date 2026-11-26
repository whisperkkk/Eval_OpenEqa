import unittest

from openeqa_eval.client import strip_thinking
from openeqa_eval.run import needs_run


class StripThinkingTest(unittest.TestCase):
    def test_removes_complete_block(self):
        self.assertEqual(strip_thinking("<think:6124>hmm</think:6124> A chair."), "A chair.")

    def test_removes_unterminated_block(self):
        self.assertEqual(strip_thinking("A chair.\n<think:6124>and then I"), "A chair.")

    def test_keeps_plain_answer(self):
        self.assertEqual(strip_thinking("  A chair.  "), "A chair.")

    def test_empty(self):
        self.assertEqual(strip_thinking(""), "")


class NeedsRunTest(unittest.TestCase):
    def test_missing_record(self):
        self.assertTrue(needs_run(None))

    def test_failed_request_retried(self):
        self.assertTrue(needs_run({"answer": None, "finish_reason": "error"}))

    def test_truncated_to_nothing_retried(self):
        # A reasoner can burn the whole budget inside its chain of thought.
        self.assertTrue(needs_run({"answer": "", "finish_reason": "length"}))

    def test_empty_but_finished_answer_kept(self):
        self.assertFalse(needs_run({"answer": "", "finish_reason": "stop"}))

    def test_answered_record_skipped(self):
        self.assertFalse(needs_run({"answer": "A chair.", "finish_reason": "stop"}))


if __name__ == "__main__":
    unittest.main()
