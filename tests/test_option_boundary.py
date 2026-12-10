"""Regression test for newline/space merges at the option-scoring boundary."""

import unittest

from src.scorer import continuation_ids


class BoundaryTokenizer:
    def encode(self, text, add_special_tokens=False):
        return {"prompt\n": [10,11], " 300": [12,13],
                "prompt\n 300": [10,99,13]}[text]


class BoundaryTests(unittest.TestCase):
    def test_target_is_not_replaced_by_a_prompt_whitespace_merge(self):
        ids, n = continuation_ids(BoundaryTokenizer(), "prompt\n", " 300", 10)
        self.assertEqual(ids,[10,11,12,13])
        self.assertEqual(n,2)
        self.assertEqual(ids[-n:],[12,13])

    def test_only_context_can_be_truncated(self):
        ids,n = continuation_ids(BoundaryTokenizer(), "prompt\n", " 300", 3)
        self.assertEqual(ids,[11,12,13])
        self.assertEqual(n,2)
        with self.assertRaises(ValueError):
            continuation_ids(BoundaryTokenizer(), "prompt\n", " 300", 2)


if __name__ == "__main__":
    unittest.main()
