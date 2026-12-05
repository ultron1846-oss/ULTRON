"""Tests for corpus loading, splitting, packing and batching."""

import unittest
from pathlib import Path

import torch

from ultron_core.bpe import train_bpe
from ultron_core.data_pipeline import (
    DataError,
    TokenWindows,
    encode_documents,
    load_documents,
    pack_tokens,
    packing_efficiency,
    split_documents,
    window_count,
)


class LoadTest(unittest.TestCase):
    def test_loads_the_documentation_tree(self):
        documents = load_documents(["docs"], min_chars=200)
        self.assertGreater(len(documents), 20)
        self.assertTrue(all(len(text) >= 200 for text in documents))

    def test_missing_path_is_loud(self):
        with self.assertRaises(DataError):
            load_documents(["no-such-directory-here"])

    def test_no_paths_given(self):
        with self.assertRaises(DataError):
            load_documents([])

    def test_min_chars_filters_short_files(self):
        with self.assertRaises(DataError):
            load_documents(["README.md"], min_chars=10_000_000)


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.documents = [f"document {index} " * 20 for index in range(20)]

    def test_train_and_validation_are_disjoint(self):
        split = split_documents(self.documents, 0.25, seed=0)
        self.assertTrue(set(split.train).isdisjoint(split.validation))
        self.assertEqual(len(split.train) + len(split.validation), len(self.documents))

    def test_hold_out_size_is_about_the_fraction(self):
        split = split_documents(self.documents, 0.25, seed=0)
        self.assertEqual(len(split.validation), 5)

    def test_split_is_deterministic_and_seeded(self):
        first = split_documents(self.documents, 0.25, seed=3)
        second = split_documents(self.documents, 0.25, seed=3)
        third = split_documents(self.documents, 0.25, seed=4)
        self.assertEqual(first.validation, second.validation)
        self.assertNotEqual(first.validation, third.validation)

    def test_validation_never_swallows_everything(self):
        split = split_documents(["a" * 10, "b" * 10], 0.99, seed=0)
        self.assertEqual(len(split.train), 1)
        self.assertEqual(len(split.validation), 1)

    def test_bad_fractions_and_tiny_corpora(self):
        with self.assertRaises(DataError):
            split_documents(self.documents, 0.0)
        with self.assertRaises(DataError):
            split_documents(self.documents, 1.0)
        with self.assertRaises(DataError):
            split_documents(["only one"], 0.1)
        with self.assertRaises(DataError):
            split_documents([], 0.1)

    def test_describe_reports_character_counts(self):
        split = split_documents(self.documents, 0.25, seed=0)
        described = split.describe()
        self.assertEqual(described["train_documents"], 15.0)
        self.assertEqual(described["validation_documents"], 5.0)
        self.assertEqual(split.train_chars + split.validation_chars,
                         sum(len(text) for text in self.documents))


class EncodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = train_bpe(Path("README.md").read_text(encoding="utf-8")[:20_000],
                                  vocab_size=280, specials=["<|endoftext|>"])

    def test_separator_between_documents(self):
        ids = encode_documents(self.tokenizer, ["alpha", "beta"],
                               separator_id=self.tokenizer.eos_token_id)
        eos = self.tokenizer.eos_token_id
        self.assertEqual(ids.count(eos), 2)
        self.assertEqual(ids, self.tokenizer.encode("alpha") + [eos]
                         + self.tokenizer.encode("beta") + [eos])

    def test_default_inserts_no_separator(self):
        ids = encode_documents(self.tokenizer, ["alpha", "beta"])
        self.assertEqual(ids, self.tokenizer.encode("alpha") + self.tokenizer.encode("beta"))

    def test_empty_documents_are_allowed(self):
        self.assertEqual(encode_documents(self.tokenizer, [""]), [])

    def test_bad_separator_and_empty_input(self):
        with self.assertRaises(DataError):
            encode_documents(self.tokenizer, ["alpha"], separator_id=10 ** 6)
        self.assertEqual(encode_documents(self.tokenizer, [""], separator_id=None), [])


class PackingTest(unittest.TestCase):
    def test_window_count_is_non_overlapping(self):
        self.assertEqual(window_count(0, 8), 0)
        self.assertEqual(window_count(9, 8), 1)
        self.assertEqual(window_count(17, 8), 1)
        self.assertEqual(window_count(18, 8), 2)
        with self.assertRaises(DataError):
            window_count(10, 0)
        with self.assertRaises(DataError):
            window_count(-1, 8)

    def test_packing_efficiency(self):
        self.assertAlmostEqual(packing_efficiency(18, 8), 1.0)
        self.assertAlmostEqual(packing_efficiency(20, 8), 18 / 20)
        self.assertEqual(packing_efficiency(5, 8), 0.0)
        with self.assertRaises(DataError):
            packing_efficiency(0, 8)

    def test_pack_shapes_and_shift(self):
        ids = list(range(100))
        windows = pack_tokens(ids, 8)
        self.assertEqual(tuple(windows.shape), (11, 9))
        self.assertEqual(windows[0].tolist(), list(range(9)))
        self.assertEqual(windows[1, 0].item(), 9)

    def test_too_few_tokens_and_bad_context(self):
        with self.assertRaises(DataError):
            pack_tokens([1, 2, 3], 8)
        with self.assertRaises(DataError):
            pack_tokens(list(range(20)), 0)


class TokenWindowsTest(unittest.TestCase):
    def setUp(self):
        self.windows = TokenWindows(pack_tokens(list(range(200)), 8))

    def test_batch_inputs_and_targets_are_shifted(self):
        inputs, targets = self.windows.batch(torch.tensor([0, 2]))
        self.assertEqual(tuple(inputs.shape), (2, 8))
        self.assertEqual(tuple(targets.shape), (2, 8))
        self.assertTrue(torch.equal(targets[:, :-1], inputs[:, 1:]))
        self.assertTrue(torch.equal(targets[:, -1], self.windows.windows[[0, 2], -1]))

    def test_bad_batches_are_rejected(self):
        with self.assertRaises(DataError):
            self.windows.batch(torch.tensor([], dtype=torch.long))
        with self.assertRaises(DataError):
            self.windows.batch(torch.tensor([len(self.windows)]))

    def test_batches_are_deterministic_per_epoch_and_differ_across_epochs(self):
        first = [inputs for inputs, _ in self.windows.batches(4, seed=0, epoch=0)]
        again = [inputs for inputs, _ in self.windows.batches(4, seed=0, epoch=0)]
        other = [inputs for inputs, _ in self.windows.batches(4, seed=0, epoch=1)]
        self.assertTrue(torch.equal(first[0], again[0]))
        self.assertFalse(torch.equal(first[0], other[0]))

    def test_partial_batches_are_dropped(self):
        batches = list(self.windows.batches(7, seed=0))
        rows = sum(batch[0].shape[0] for batch in batches)
        self.assertEqual(rows, (len(self.windows) // 7) * 7)

    def test_summary_and_shape_validation(self):
        summary = self.windows.summary()
        self.assertEqual(summary["context"], 8.0)
        self.assertEqual(summary["windows"], float(len(self.windows)))
        with self.assertRaises(DataError):
            TokenWindows(torch.zeros(3))
        with self.assertRaises(DataError):
            TokenWindows(torch.zeros(3, 1))
        with self.assertRaises(DataError):
            self.windows.batches(0)


if __name__ == "__main__":
    unittest.main()
