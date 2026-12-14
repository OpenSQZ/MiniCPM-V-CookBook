import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ocrcpm.pipeline import _normalize_crop_text, _truncate_repetitive_suffix  # noqa: E402


class TruncateRepetitiveSuffixTest(unittest.TestCase):
    def test_keeps_table_of_contents_dot_leaders(self):
        toc = (
            "Contents\n"
            "Introduction . . . . . . . . . . . . . . . . . . . . 1\n"
            "Related Work . . . . . . . . . . . . . . . . . . 4\n"
            "Method . . . . . . . . . . . . . . . . . . . . . . 7"
        )
        self.assertEqual(_truncate_repetitive_suffix(toc), toc)
        self.assertIn("Method", _normalize_crop_text(toc, "text"))

    def test_keeps_text_after_an_internal_repeated_run(self):
        text = (
            "Q1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
            "total 42 and the remaining paragraph text continues here"
        )
        self.assertEqual(_truncate_repetitive_suffix(text), text)

    def test_cuts_trailing_decoding_loop(self):
        text = "The model is good. " + "and then it repeats this phrase again " * 20
        self.assertEqual(_truncate_repetitive_suffix(text), "The model is good.")

    def test_cuts_trailing_loop_ending_in_partial_copy(self):
        text = "Header line. " + "one two three four five six " * 5 + "one two"
        self.assertEqual(_truncate_repetitive_suffix(text), "Header line.")

    def test_keeps_two_trailing_copies(self):
        text = "Some leading words here that make this text long enough. " + "one two three four five six " * 2
        self.assertEqual(_truncate_repetitive_suffix(text), text)


if __name__ == "__main__":
    unittest.main()
