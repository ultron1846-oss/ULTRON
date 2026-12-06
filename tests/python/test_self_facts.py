"""Facts Ultron states about itself must be true, bounded and split honestly.

Three properties are worth failing a build over. A fact that restates a number the
repository already computes has to *be* that number, not a copy that drifts. Every fact has
to leave room in a 48-token context for the answer, or the model is being asked to answer a
question it cannot read. And a held-out split has to be disjoint in the thing it claims to
hold out - wordings or facts - or the recall number measures memorisation.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ultron_core.bpe import train_bpe  # noqa: E402
from ultron_core.lm import LMConfig, estimate_parameters  # noqa: E402
from ultron_core.self_facts import (  # noqa: E402
    FactError,
    fact_table,
    fits,
    measured_facts,
    preset_facts,
    question,
    split_facts,
    split_wordings,
    training_examples,
    wordings,
)
from ultron_core.sft import ChatFormat  # noqa: E402


def tokenizer():
    """A tokenizer built from the factory's own text, as the real run does."""
    text = " ".join(question(fact, template) for fact in fact_table()
                    for template in wordings(fact.family))
    text += " " + " ".join(fact.answer for fact in fact_table())
    return train_bpe(text + " " + text, vocab_size=320,
                     specials=ChatFormat().specials())


class DerivedFactTests(unittest.TestCase):
    def test_a_preset_fact_is_the_number_the_repository_computes(self):
        facts = {fact.key: fact for fact in preset_facts(ROOT)}
        parameters = LMConfig(**{
            key: value for key, value in
            __import__("json").loads((ROOT / "config" / "sixty-million.json").read_text())
            ["model"].items()
        })
        expected = int(estimate_parameters(parameters)["unique"])
        self.assertEqual(facts["sixty-million.parameters"].answer, str(expected))
        self.assertEqual(expected, 63_718_400)

    def test_every_preset_in_the_directory_yields_facts(self):
        names = {fact.name for fact in preset_facts(ROOT)}
        self.assertIn("flagship", names)
        self.assertGreaterEqual(len(names), 4)

    def test_derived_facts_say_where_they_came_from(self):
        for fact in preset_facts(ROOT):
            self.assertTrue(fact.provenance, fact.key)
            self.assertEqual(fact.source, "derived")


class MeasuredFactTests(unittest.TestCase):
    def test_a_measured_number_names_the_revision_and_the_machine(self):
        for fact in measured_facts():
            self.assertIn("2d3f608", fact.provenance)
            self.assertIn("core", fact.provenance, fact.key)
            self.assertEqual(fact.source, "measured")

    def test_measured_facts_do_not_repeat_a_derived_key(self):
        keys = [fact.key for fact in fact_table()]
        self.assertEqual(len(keys), len(set(keys)))


class AnswerFormatTests(unittest.TestCase):
    def test_answers_are_short_ascii_and_unpunctuated(self):
        for fact in fact_table():
            self.assertTrue(fact.answer.isascii(), fact.key)
            self.assertNotIn(",", fact.answer)
            self.assertNotIn(" ", fact.answer)
            self.assertLessEqual(len(fact.answer), 12, fact.key)

    def test_every_family_has_more_than_one_wording(self):
        families = {fact.family for fact in fact_table()}
        for family in families:
            self.assertGreaterEqual(len(wordings(family)), 3, family)

    def test_an_unknown_family_is_refused(self):
        with self.assertRaises(FactError):
            wordings("telepathy")


class BudgetTests(unittest.TestCase):
    def test_every_fact_fits_a_48_token_context_after_tokenisation(self):
        chat = ChatFormat()
        model_tokenizer = tokenizer()
        too_long = [example.prompt for example in training_examples(fact_table())
                    if not fits(example, model_tokenizer, 48, chat)]
        self.assertEqual(too_long, [])

    def test_a_longer_question_is_reported_rather_than_silently_truncated(self):
        from ultron_core.sft import InstructionExample

        example = InstructionExample(prompt="parameters of " + "x" * 400, answer="1")
        self.assertFalse(fits(example, tokenizer(), 48, ChatFormat()))

    def test_examples_cover_every_fact_in_every_wording(self):
        facts = fact_table()
        examples = training_examples(facts)
        self.assertEqual(len(examples), sum(len(wordings(fact.family)) for fact in facts))


class SplitTests(unittest.TestCase):
    def test_the_wording_split_is_disjoint_and_covers_everything(self):
        train, held_out = split_wordings()
        self.assertTrue(train and held_out)
        self.assertFalse(set(train) & set(held_out))
        families = {fact.family for fact in fact_table()}
        self.assertEqual(set(train) | set(held_out),
                         {(family, template) for family in families
                          for template in wordings(family)})

    def test_the_fact_split_is_disjoint_and_seeded(self):
        facts = fact_table()
        train, held_out = split_facts(facts, held_out_fraction=0.25, seed=7)
        self.assertTrue(train and held_out)
        self.assertFalse({fact.key for fact in train} & {fact.key for fact in held_out})
        self.assertEqual(split_facts(facts, held_out_fraction=0.25, seed=7)[1], held_out)

    def test_a_split_that_would_leave_nothing_is_refused(self):
        with self.assertRaises(FactError):
            split_facts(fact_table(), held_out_fraction=1.0, seed=0)


if __name__ == "__main__":
    unittest.main()
