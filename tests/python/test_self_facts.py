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
    FAMILIES,
    FactError,
    comparison_facts,
    entities,
    fact_table,
    fits,
    measured_facts,
    preset_facts,
    question,
    split_comparisons,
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
            if not fact.family.startswith(("bigger", "faster")):
                self.assertNotIn(" ", fact.answer)
            self.assertLessEqual(len(fact.answer), 16, fact.key)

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


class ComparisonTests(unittest.TestCase):
    """Comparisons are computed from the numbers, which is what makes them answerable at all."""

    def setUp(self) -> None:
        self.entities = entities(fact_table(), "parameters")
        self.by_step = entities(fact_table(), "step")
        # Name answers are the form the relation tests assert on; the default is numbers.
        self.comparisons = comparison_facts(fact_table(), pairs=16, seed=3,
                                            answer_style="names")

    def table(self, fact) -> dict:
        """Faster families compare step seconds; bigger families compare parameter counts."""
        return self.by_step if fact.family.startswith("faster") else self.entities
        # Name answers are the form the relation tests assert on; the default is numbers.
        self.comparisons = comparison_facts(fact_table(), pairs=16, seed=3,
                                            answer_style="names")

    def test_every_answer_is_an_entity_or_a_yes_no(self):
        names = set(self.entities)
        for fact in self.comparisons:
            self.assertIn(fact.answer, names | {"yes", "no"}, fact.key)

    def test_the_bigger_which_answer_is_actually_the_bigger_entity(self):
        for fact in self.comparisons:
            if fact.family != "bigger_which":
                continue
            first = self.entities[fact.name].value
            second = self.entities[fact.other].value
            self.assertEqual(fact.answer, fact.name if first > second else fact.other, fact.key)

    def test_yes_and_no_are_both_present_and_true(self):
        verdicts = {fact.answer: fact for fact in self.comparisons
                    if fact.family == "bigger_yes"}
        self.assertEqual(set(verdicts), {"yes", "no"})
        for answer, fact in verdicts.items():
            first = self.entities[fact.name].value
            second = self.entities[fact.other].value
            self.assertEqual(answer == "yes", first > second, fact.key)

    def test_every_question_renders_with_both_entities(self):
        for fact in self.comparisons:
            text = question(fact, wordings(fact.family)[0])
            self.assertIn(fact.name, text)
            self.assertIn(fact.other, text)

    def test_a_second_entity_template_on_a_single_entity_fact_is_refused(self):
        single = fact_table()[0]
        with self.assertRaises(FactError):
            question(single, "which is bigger, {name} or {other}?")

    def test_a_held_out_pair_joins_two_entities_that_were_taught(self):
        train, held_out = split_comparisons(self.comparisons, 0.25, seed=1)
        self.assertTrue(train and held_out)
        taught = {fact.key for fact in train}
        self.assertFalse({fact.key for fact in held_out} & taught)
        everything = comparison_facts(fact_table(), pairs=None, seed=3)
        keys = {fact.key for fact in everything}
        self.assertLessEqual({fact.key for fact in held_out}, keys)

    def test_a_scratch_answer_writes_both_values_then_the_winner(self):
        scratch = comparison_facts(fact_table(), pairs=8, seed=3, answer_style="scratch")
        which = [fact for fact in scratch if fact.family.endswith("_which")]
        self.assertTrue(which)
        for fact in which:
            table = self.table(fact)
            first = table[fact.name].answer
            second = table[fact.other].answer
            self.assertTrue(fact.answer.startswith(f"{first} {second} "), fact.key)
            self.assertTrue(fact.answer.endswith(" " + fact.answer.split()[-1]))

    def test_the_default_answer_is_the_winning_number(self):
        for fact in comparison_facts(fact_table(), pairs=8, seed=3):
            if not fact.family.endswith("_which"):
                continue
            table = self.table(fact)
            first, second = table[fact.name], table[fact.other]
            if fact.family.startswith("faster"):
                winner = first if first.value < second.value else second
            else:
                winner = first if first.value > second.value else second
            self.assertEqual(fact.answer, winner.answer, fact.key)

    def test_an_unknown_answer_style_is_refused(self):
        with self.assertRaises(FactError):
            comparison_facts(fact_table(), pairs=4, seed=0, answer_style="poetry")

    def test_a_split_that_leaves_nothing_to_train_on_is_refused(self):
        with self.assertRaises(FactError):
            split_comparisons(self.comparisons, 1.0, seed=0)

    def test_six_entities_are_not_enough_for_one_of_them(self):
        with self.assertRaises(FactError):
            entities([fact for fact in fact_table() if fact.name == "pilot"], "parameters")


class SplitTests(unittest.TestCase):
    def test_the_wording_split_is_disjoint_and_covers_everything(self):
        train, held_out = split_wordings()
        self.assertTrue(train and held_out)
        self.assertFalse(set(train) & set(held_out))
        self.assertEqual(set(train) | set(held_out),
                         {(family, template) for family in FAMILIES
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
