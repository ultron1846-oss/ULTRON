"""Tests for the byte-level BPE tokenizer."""

import unittest
from pathlib import Path

from ultron_core.bpe import (
    BPEError,
    BPETokenizer,
    corpus_token_count,
    pretokenize,
    train_bpe,
)

PROBE = "Ultron solves exact physics: Schrödinger, 3/4 + 5/8, and 🚀 too.\n"


class PretokenizeTest(unittest.TestCase):
    def test_splits_words_whitespace_and_punctuation(self):
        self.assertEqual(pretokenize("a b, c"), ["a", " ", "b", ",", " ", "c"])

    def test_keeps_runs_together(self):
        self.assertEqual(pretokenize("12345"), ["12345"])

    def test_rejects_non_strings_and_empty_patterns(self):
        with self.assertRaises(BPEError):
            pretokenize(None)  # type: ignore[arg-type]
        with self.assertRaises(BPEError):
            pretokenize("abc", "")


class TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        corpus = Path("README.md").read_text(encoding="utf-8")[:60_000]
        cls.corpus = corpus
        cls.tokenizer = train_bpe(corpus, vocab_size=320, specials=["<|endoftext|>"])

    def test_vocabulary_size_is_what_was_asked_for(self):
        self.assertEqual(self.tokenizer.vocab_size, 320)
        self.assertGreater(len(self.tokenizer.merges), 0)

    def test_merges_reduce_the_token_count_below_bytes(self):
        tokens = len(self.tokenizer.encode(self.corpus))
        self.assertLess(tokens, len(self.corpus.encode("utf-8")))

    def test_compression_beats_one_character_per_token(self):
        self.assertGreater(self.tokenizer.compression(self.corpus), 1.2)

    def test_training_is_deterministic(self):
        again = train_bpe(self.corpus[:10_000], vocab_size=300)
        third = train_bpe(self.corpus[:10_000], vocab_size=300)
        self.assertEqual(again.merges, third.merges)

    def test_vocab_size_below_the_alphabet_is_refused(self):
        with self.assertRaises(BPEError):
            train_bpe("hello", vocab_size=200)
        with self.assertRaises(BPEError):
            train_bpe("hello", vocab_size=260, specials=["<s>", "</s>", "<pad>", "<unk>", "<|x|>"])

    def test_empty_corpus_is_refused(self):
        with self.assertRaises(BPEError):
            train_bpe("", vocab_size=300)

    def test_specials_are_not_merged_into_bytes(self):
        tokenizer = train_bpe("a<|endoftext|>a<|endoftext|>a" * 50, vocab_size=300,
                              specials=["<|endoftext|>"])
        ids = tokenizer.encode("a<|endoftext|>a")
        self.assertIn(tokenizer.eos_token_id, ids)


class RoundTripTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = train_bpe(Path("README.md").read_text(encoding="utf-8")[:40_000],
                                  vocab_size=300, specials=["<|endoftext|>"])

    def test_ascii_roundtrip(self):
        text = "The quick brown fox, 12345 -- exact."
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_unicode_roundtrip(self):
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(PROBE)), PROBE)

    def test_unseen_scripts_fall_back_to_bytes(self):
        for text in ("こんにちは世界", "Привет", "🌍🌑", "\t\n  "):
            with self.subTest(text=text):
                self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_empty_string_encodes_to_nothing(self):
        self.assertEqual(self.tokenizer.encode(""), [])
        self.assertEqual(self.tokenizer.decode([]), "")

    def test_batch_matches_individual_encoding(self):
        texts = ["a b", PROBE, ""]
        self.assertEqual(self.tokenizer.encode_batch(texts),
                         [self.tokenizer.encode(text) for text in texts])

    def test_specials_can_be_skipped_when_decoding(self):
        ids = self.tokenizer.encode("ab<|endoftext|>cd")
        self.assertEqual(self.tokenizer.decode(ids, skip_special_tokens=True), "abcd")

    def test_token_bytes_expands_to_the_original(self):
        ids = self.tokenizer.encode("physics")
        joined = b"".join(self.tokenizer.token_bytes(token) for token in ids)
        self.assertEqual(joined, b"physics")

    def test_rejects_non_strings_and_bad_ids(self):
        with self.assertRaises(BPEError):
            self.tokenizer.encode(5)  # type: ignore[arg-type]
        with self.assertRaises(BPEError):
            self.tokenizer.decode(5)  # type: ignore[arg-type]
        with self.assertRaises(BPEError):
            self.tokenizer.token_bytes(-1)
        with self.assertRaises(BPEError):
            self.tokenizer.token_bytes(self.tokenizer.vocab_size + 10)


class PersistenceTest(unittest.TestCase):
    def test_save_and_load_preserve_encodings(self):
        import tempfile

        tokenizer = train_bpe(Path("README.md").read_text(encoding="utf-8")[:20_000],
                              vocab_size=280, specials=["<|endoftext|>"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            restored = BPETokenizer.load(path)
        self.assertEqual(restored.merges, tokenizer.merges)
        self.assertEqual(restored.specials, tokenizer.specials)
        self.assertEqual(restored.encode(PROBE), tokenizer.encode(PROBE))
        self.assertEqual(restored.vocab_size, tokenizer.vocab_size)

    def test_bad_version_is_rejected(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            path.write_text(json.dumps({"version": 99, "merges": [], "specials": []}))
            with self.assertRaises(BPEError):
                BPETokenizer.load(path)

    def test_corpus_token_count(self):
        tokenizer = train_bpe("alpha beta gamma " * 40, vocab_size=270)
        self.assertEqual(corpus_token_count(tokenizer, ["alpha beta"] * 3), 3 * len(tokenizer.encode("alpha beta")))
        self.assertGreater(tokenizer.describe()["vocab_size"], 256)


if __name__ == "__main__":
    unittest.main()
