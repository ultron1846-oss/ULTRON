"""Tests for finite automata.

The strongest oracle here is language equivalence by exhaustive enumeration: for
small alphabets, two machines agreeing on every word up to length 6 is a much
better test than inspecting their structure.
"""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.automata import (  # noqa: E402
    AutomataError,
    DFA,
    NFA,
    accepts,
    complement,
    dfa_from_nfa,
    equivalent,
    intersection,
    minimise,
    nfa_from_regex,
    reachable_states,
    run,
    shortest_distinguishing_word,
    union,
    words_up_to,
)


def even_as() -> DFA:
    """Accepts strings over {a} of even length."""
    return DFA(
        states=frozenset({"e", "o"}),
        alphabet=frozenset({"a"}),
        transition={("e", "a"): "o", ("o", "a"): "e"},
        start="e",
        accept=frozenset({"e"}),
    )


def ends_with_b() -> DFA:
    """Accepts strings over {a, b} ending in b."""
    return DFA(
        states=frozenset({"s", "f"}),
        alphabet=frozenset({"a", "b"}),
        transition={
            ("s", "a"): "s", ("s", "b"): "f",
            ("f", "a"): "s", ("f", "b"): "f",
        },
        start="s",
        accept=frozenset({"f"}),
    )


def redundant_ends_with_b() -> DFA:
    """Same language as ends_with_b, with an unreachable state added."""
    return DFA(
        states=frozenset({"s", "f", "unreachable"}),
        alphabet=frozenset({"a", "b"}),
        transition={
            ("s", "a"): "s", ("s", "b"): "f",
            ("f", "a"): "s", ("f", "b"): "f",
            ("unreachable", "a"): "unreachable", ("unreachable", "b"): "s",
        },
        start="s",
        accept=frozenset({"f"}),
    )


def same_language(left, right, length=6):
    return all(left.accepts(word) == right.accepts(word)
               for word in words_up_to(DFA(
                   states=frozenset({"x"}), alphabet=left.alphabet,
                   transition={("x", "a"): "x"} if "a" in left.alphabet else
                              {("x", "b"): "x"},
                   start="x", accept=frozenset(),
               ), length))


class ValidationTest(unittest.TestCase):
    def test_start_state_must_exist(self):
        with self.assertRaises(AutomataError):
            DFA(states=frozenset({"a"}), alphabet=frozenset({"x"}),
                transition={}, start="b", accept=frozenset())

    def test_accept_states_must_exist(self):
        with self.assertRaises(AutomataError):
            DFA(states=frozenset({"a"}), alphabet=frozenset({"x"}),
                transition={}, start="a", accept=frozenset({"zz"}))

    def test_transition_symbol_must_be_in_alphabet(self):
        with self.assertRaises(AutomataError):
            DFA(states=frozenset({"a"}), alphabet=frozenset({"x"}),
                transition={("a", "y"): "a"}, start="a", accept=frozenset())

    def test_transition_target_must_exist(self):
        with self.assertRaises(AutomataError):
            DFA(states=frozenset({"a"}), alphabet=frozenset({"x"}),
                transition={("a", "x"): "zz"}, start="a", accept=frozenset())

    def test_empty_state_set_rejected(self):
        with self.assertRaises(AutomataError):
            DFA(states=frozenset(), alphabet=frozenset({"a"}),
                transition={}, start="a", accept=frozenset())

    def test_multi_character_symbol_rejected(self):
        with self.assertRaises(AutomataError):
            DFA(states=frozenset({"a"}), alphabet=frozenset({"ab"}),
                transition={}, start="a", accept=frozenset())

    def test_nfa_bad_symbol(self):
        with self.assertRaises(AutomataError):
            NFA(states=frozenset({"a"}), alphabet=frozenset({"x"}),
                transition={("a", "y"): frozenset({"a"})}, start="a",
                accept=frozenset())


class SimulationTest(unittest.TestCase):
    def test_even_length_accepted(self):
        machine = even_as()
        self.assertTrue(machine.accepts(""))
        self.assertTrue(machine.accepts("aa"))
        self.assertFalse(machine.accepts("a"))

    def test_run_traces_states(self):
        self.assertEqual(even_as().run("aa"), ("e", "o", "e"))

    def test_rejection_stops_at_missing_transition(self):
        machine = DFA(states=frozenset({"a"}), alphabet=frozenset({"x"}),
                      transition={}, start="a", accept=frozenset({"a"}))
        self.assertEqual(machine.run("x"), ("a",))
        self.assertFalse(machine.accepts("x"))

    def test_partial_transition_is_rejection_not_acceptance(self):
        # The classic bug: a word that dies mid-way must not be accepted just
        # because the state it died in happens to accept.
        machine = DFA(states=frozenset({"a"}), alphabet=frozenset({"x"}),
                      transition={}, start="a", accept=frozenset({"a"}))
        self.assertFalse(machine.accepts("xx"))

    def test_step(self):
        self.assertEqual(even_as().step("e", "a"), "o")
        self.assertIsNone(even_as().step("e", "b"))

    def test_completeness(self):
        self.assertTrue(ends_with_b().is_complete())
        # Two states over {a, b} with only the a-transitions defined.
        partial = DFA(
            states=frozenset({"s", "f"}),
            alphabet=frozenset({"a", "b"}),
            transition={("s", "a"): "f", ("f", "a"): "s"},
            start="s",
            accept=frozenset({"f"}),
        )
        self.assertFalse(partial.is_complete())

    def test_runner_helpers(self):
        self.assertTrue(accepts(even_as(), "aa"))
        self.assertEqual(run(even_as(), "a"), ("e", "o"))

    def test_helper_rejects_non_automaton(self):
        with self.assertRaises(AutomataError):
            accepts("not an automaton", "a")


class NFATest(unittest.TestCase):
    def test_epsilon_closure(self):
        machine = NFA(
            states=frozenset({"a", "b", "c"}),
            alphabet=frozenset({"x"}),
            transition={("a", ""): frozenset({"b"}), ("b", ""): frozenset({"c"})},
            start="a",
            accept=frozenset({"c"}),
        )
        self.assertEqual(machine.epsilon_closure(["a"]), frozenset({"a", "b", "c"}))

    def test_accepts_through_epsilon(self):
        machine = NFA(
            states=frozenset({"a", "b"}),
            alphabet=frozenset({"x"}),
            transition={("a", ""): frozenset({"b"})},
            start="a",
            accept=frozenset({"b"}),
        )
        self.assertTrue(machine.accepts(""))

    def test_nondeterministic_choice(self):
        machine = NFA(
            states=frozenset({"a", "b", "c"}),
            alphabet=frozenset({"x"}),
            transition={("a", "x"): frozenset({"b", "c"})},
            start="a",
            accept=frozenset({"c"}),
        )
        self.assertTrue(machine.accepts("x"))

    def test_active_states_shrink_to_empty(self):
        machine = NFA(
            states=frozenset({"a"}),
            alphabet=frozenset({"x"}),
            transition={},
            start="a",
            accept=frozenset({"a"}),
        )
        self.assertEqual(machine.active_states("x"), frozenset())
        self.assertFalse(machine.accepts("x"))


class DeterminisationTest(unittest.TestCase):
    def test_matches_regex_language(self):
        machine = dfa_from_nfa(nfa_from_regex("(a|b)*b", "ab"))
        expected = ends_with_b()
        self.assertTrue(same_language(machine, expected))

    def test_result_is_deterministic_and_complete(self):
        machine = dfa_from_nfa(nfa_from_regex("(a|b)*b", "ab"))
        self.assertTrue(machine.is_complete())
        for state in machine.states:
            for symbol in machine.alphabet:
                self.assertIn((state, symbol), machine.transition)

    def test_subset_count_is_reasonable(self):
        machine = dfa_from_nfa(nfa_from_regex("(a|b)*abb", "ab"))
        self.assertLessEqual(machine.state_count(), 8)

    def test_equivalence_with_hand_built_machine(self):
        machine = dfa_from_nfa(nfa_from_regex("(a|b)*b", "ab"))
        self.assertTrue(equivalent(machine, ends_with_b()))


class RegexTest(unittest.TestCase):
    def test_literal(self):
        machine = nfa_from_regex("a", "ab")
        self.assertTrue(machine.accepts("a"))
        self.assertFalse(machine.accepts("aa"))

    def test_star(self):
        machine = nfa_from_regex("a*", "ab")
        for word in ("", "a", "aa", "aaa"):
            self.assertTrue(machine.accepts(word))
        self.assertFalse(machine.accepts("b"))

    def test_plus_requires_at_least_one(self):
        machine = nfa_from_regex("a+", "ab")
        self.assertFalse(machine.accepts(""))
        self.assertTrue(machine.accepts("a"))

    def test_question_mark_optional(self):
        machine = nfa_from_regex("ab?", "ab")
        self.assertTrue(machine.accepts("a"))
        self.assertTrue(machine.accepts("ab"))
        self.assertFalse(machine.accepts("abb"))

    def test_alternation(self):
        machine = nfa_from_regex("a|b", "ab")
        self.assertTrue(machine.accepts("a"))
        self.assertTrue(machine.accepts("b"))
        self.assertFalse(machine.accepts("ab"))

    def test_grouping_and_star(self):
        machine = nfa_from_regex("(ab)*", "ab")
        self.assertTrue(machine.accepts(""))
        self.assertTrue(machine.accepts("abab"))
        self.assertFalse(machine.accepts("aba"))

    def test_unbalanced_parentheses(self):
        with self.assertRaises(AutomataError):
            nfa_from_regex("(ab", "ab")

    def test_dangling_operator(self):
        with self.assertRaises(AutomataError):
            nfa_from_regex("a|", "ab")

    def test_symbol_outside_alphabet(self):
        with self.assertRaises(AutomataError):
            nfa_from_regex("c", "ab")

    def test_non_string_pattern(self):
        with self.assertRaises(AutomataError):
            nfa_from_regex(None, "ab")


class MinimisationTest(unittest.TestCase):
    def test_minimal_machine_is_equivalent(self):
        machine = minimise(ends_with_b())
        self.assertTrue(equivalent(machine, ends_with_b()))

    def test_redundant_states_are_merged(self):
        reduced = minimise(redundant_ends_with_b())
        self.assertEqual(reduced.state_count(), 2)
        self.assertTrue(equivalent(reduced, ends_with_b()))

    def test_already_minimal_stays_same_size(self):
        self.assertEqual(minimise(ends_with_b()).state_count(), 2)

    def test_minimising_twice_is_stable(self):
        once = minimise(redundant_ends_with_b())
        self.assertEqual(minimise(once).state_count(), once.state_count())

    def test_completed_machine_accepts_same_words(self):
        self.assertTrue(equivalent(minimise(even_as()), even_as()))

    def test_reachable_states(self):
        self.assertEqual(reachable_states(redundant_ends_with_b()), frozenset({"s", "f"}))


class EquivalenceTest(unittest.TestCase):
    def test_identical_machines_equivalent(self):
        self.assertTrue(equivalent(ends_with_b(), ends_with_b()))

    def test_unreachable_state_does_not_change_language(self):
        self.assertTrue(equivalent(ends_with_b(), redundant_ends_with_b()))

    def test_different_languages_not_equivalent(self):
        other = DFA(
            states=frozenset({"s", "f"}),
            alphabet=frozenset({"a", "b"}),
            transition={
                ("s", "a"): "f", ("s", "b"): "s",
                ("f", "a"): "s", ("f", "b"): "f",
            },
            start="s",
            accept=frozenset({"f"}),
        )
        self.assertFalse(equivalent(other, ends_with_b()))

    def test_distinguishing_word_found(self):
        other = DFA(
            states=frozenset({"s", "f"}),
            alphabet=frozenset({"a", "b"}),
            transition={
                ("s", "a"): "f", ("s", "b"): "s",
                ("f", "a"): "s", ("f", "b"): "f",
            },
            start="s",
            accept=frozenset({"f"}),
        )
        word = shortest_distinguishing_word(other, ends_with_b())
        self.assertIsNotNone(word)
        self.assertTrue(other.accepts(word) != ends_with_b().accepts(word))

    def test_equivalent_machines_have_no_witness(self):
        self.assertIsNone(shortest_distinguishing_word(ends_with_b(), redundant_ends_with_b()))

    def test_disjoint_alphabets_rejected(self):
        only_x = DFA(states=frozenset({"p"}), alphabet=frozenset({"x"}),
                     transition={("p", "x"): "p"}, start="p", accept=frozenset())
        with self.assertRaises(AutomataError):
            equivalent(even_as(), only_x)


class ClosureTest(unittest.TestCase):
    def test_complement_flips_acceptance(self):
        machine = ends_with_b()
        flipped = complement(machine)
        for word in ("", "a", "b", "ab", "bb", "aba"):
            self.assertNotEqual(flipped.accepts(word), machine.accepts(word))

    def test_complement_twice_is_original_language(self):
        self.assertTrue(equivalent(complement(complement(ends_with_b())), ends_with_b()))

    def test_union(self):
        even = DFA(states=frozenset({"e", "o"}), alphabet=frozenset({"a"}),
                   transition={("e", "a"): "o", ("o", "a"): "e"},
                   start="e", accept=frozenset({"e"}))
        only_a = DFA(states=frozenset({"x"}), alphabet=frozenset({"a"}),
                     transition={("x", "a"): "x"}, start="x", accept=frozenset())
        combined = union(even, only_a)
        for word in ("", "a", "aa"):
            self.assertEqual(combined.accepts(word), even.accepts(word) or only_a.accepts(word))

    def test_intersection(self):
        left = DFA(states=frozenset({"e", "o"}), alphabet=frozenset({"a"}),
                   transition={("e", "a"): "o", ("o", "a"): "e"},
                   start="e", accept=frozenset({"e"}))
        right = DFA(states=frozenset({"p", "q"}), alphabet=frozenset({"a"}),
                    transition={("p", "a"): "q", ("q", "a"): "p"},
                    start="p", accept=frozenset({"q"}))
        combined = intersection(left, right)
        for word in ("", "a", "aa", "aaa"):
            self.assertEqual(combined.accepts(word),
                             left.accepts(word) and right.accepts(word))

    def test_intersection_of_complements_is_empty(self):
        machine = ends_with_b()
        empty = intersection(machine, complement(machine))
        for word in ("", "a", "b", "ab", "bb"):
            self.assertFalse(empty.accepts(word))

    def test_union_with_complement_is_universal(self):
        machine = ends_with_b()
        universal = union(machine, complement(machine))
        for word in ("", "a", "b", "ab", "bb", "abba"):
            self.assertTrue(universal.accepts(word))


class EnumerationTest(unittest.TestCase):
    def test_words_up_to_length(self):
        machine = even_as()
        generated = list(words_up_to(machine, 2))
        self.assertEqual(generated, ["", "a", "aa"])

    def test_negative_length_rejected(self):
        with self.assertRaises(AutomataError):
            list(words_up_to(even_as(), -1))

    def test_two_symbol_alphabet(self):
        machine = ends_with_b()
        generated = list(words_up_to(machine, 1))
        self.assertEqual(generated, ["", "a", "b"])


if __name__ == "__main__":
    unittest.main()
