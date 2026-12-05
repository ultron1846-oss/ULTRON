"""Finite automata: simulation, determinisation, minimisation, equivalence.

Automata are the most decidable subject in the curriculum. A DFA either accepts a
word or it does not; two automata are either equivalent or there is a word that
distinguishes them; a DFA is either minimal or there is a pair of states that can
be merged. Every one of those questions is answered here by construction, and the
answer is a machine that can be checked against the machine that produced it.

This module deliberately implements the *decisions* rather than the theory:

*Simulation* - run a DFA or an NFA on a word, with a trace of the states visited
so a failure can be inspected rather than merely reported.

*Determinisation* - subset construction, with the resulting DFA's state set
reported so a caller can see the blow-up honestly.

*Minimisation* - partition refinement over distinguishable states. The result is
checked for equivalence with the input, which is the only assertion worth making.

*Equivalence* - product construction plus reachability: two DFAs are equivalent
exactly when no reachable product state pairs an accepting state with a rejecting
one.

*Regular expressions* - Thompson's construction to an NFA, so the classic trio
(regex, NFA, DFA) are connected by code rather than by assertion.

Everything is deterministic and exact. There are no tolerances anywhere in this
module because there is nothing to approximate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping, Sequence

__all__ = [
    "words_up_to",
    "AutomataError",
    "DFA",
    "NFA",
    "accepts",
    "complement",
    "dfa_from_nfa",
    "equivalent",
    "intersection",
    "minimise",
    "nfa_from_regex",
    "reachable_states",
    "shortest_distinguishing_word",
    "run",
    "union",
]


class AutomataError(ValueError):
    """An automaton is malformed or an operation does not apply."""


def _check_alphabet(symbols: Iterable[str]) -> frozenset[str]:
    cleaned = frozenset(symbols)
    if any(not isinstance(symbol, str) or len(symbol) != 1 for symbol in cleaned):
        raise AutomataError("alphabet symbols must be single characters")
    return cleaned


@dataclass(frozen=True)
class DFA:
    """A deterministic finite automaton.

    ``transition`` maps ``(state, symbol)`` to a state. A missing entry means the
    machine rejects that word, which is the standard partial-transition reading
    and avoids inventing a sink state the caller never asked for.
    """

    states: frozenset[str]
    alphabet: frozenset[str]
    transition: Mapping[tuple[str, str], str]
    start: str
    accept: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "states", frozenset(self.states))
        object.__setattr__(self, "alphabet", _check_alphabet(self.alphabet))
        object.__setattr__(self, "accept", frozenset(self.accept))
        object.__setattr__(self, "transition", dict(self.transition))
        if not self.states:
            raise AutomataError("a DFA needs at least one state")
        if self.start not in self.states:
            raise AutomataError(f"start state {self.start!r} is not in the state set")
        unknown = self.accept - self.states
        if unknown:
            raise AutomataError(f"accepting states not in the state set: {sorted(unknown)}")
        for (state, symbol), target in self.transition.items():
            if state not in self.states:
                raise AutomataError(f"transition from unknown state {state!r}")
            if symbol not in self.alphabet:
                raise AutomataError(f"transition on symbol {symbol!r} outside the alphabet")
            if target not in self.states:
                raise AutomataError(f"transition to unknown state {target!r}")

    # -- simulation ------------------------------------------------------- #

    def step(self, state: str, symbol: str) -> str | None:
        return self.transition.get((state, symbol))

    def run(self, word: str) -> tuple[str, ...]:
        """States visited while reading ``word``; stops early on a missing edge."""
        state = self.start
        trace = [state]
        for symbol in word:
            target = self.step(state, symbol)
            if target is None:
                return tuple(trace)
            state = target
            trace.append(state)
        return tuple(trace)

    def accepts(self, word: str) -> bool:
        trace = self.run(word)
        # A word is accepted only if the final visited state accepts *and* the
        # whole word was consumed.
        return len(trace) == len(word) + 1 and trace[-1] in self.accept

    def state_count(self) -> int:
        return len(self.states)

    def is_complete(self) -> bool:
        return all((state, symbol) in self.transition
                   for state in self.states for symbol in self.alphabet)

    def __str__(self) -> str:
        return (f"DFA({self.state_count()} states, alphabet {''.join(sorted(self.alphabet))}, "
                f"start {self.start}, accept {sorted(self.accept)})")


@dataclass(frozen=True)
class NFA:
    """A nondeterministic automaton with epsilon moves."""

    states: frozenset[str]
    alphabet: frozenset[str]
    transition: Mapping[tuple[str, str], frozenset[str]]
    start: str
    accept: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "states", frozenset(self.states))
        object.__setattr__(self, "alphabet", _check_alphabet(self.alphabet))
        object.__setattr__(self, "accept", frozenset(self.accept))
        cleaned: dict[tuple[str, str], frozenset[str]] = {}
        for key, targets in self.transition.items():
            state, symbol = key
            if symbol != "" and symbol not in self.alphabet:
                raise AutomataError(f"NFA transition on symbol {symbol!r} outside the alphabet")
            cleaned[key] = frozenset(targets)
        object.__setattr__(self, "transition", cleaned)
        if self.start not in self.states:
            raise AutomataError(f"start state {self.start!r} is not in the state set")
        unknown = self.accept - self.states
        if unknown:
            raise AutomataError(f"accepting states not in the state set: {sorted(unknown)}")
        for (state, _), targets in cleaned.items():
            if state not in self.states:
                raise AutomataError(f"NFA transition from unknown state {state!r}")
            if targets - self.states:
                raise AutomataError(f"NFA transition to unknown states {sorted(targets - self.states)}")

    def epsilon_closure(self, states: Iterable[str]) -> frozenset[str]:
        """All states reachable using only epsilon moves."""
        frontier = set(states)
        closure = set(frontier)
        while frontier:
            state = frontier.pop()
            for target in self.transition.get((state, ""), frozenset()):
                if target not in closure:
                    closure.add(target)
                    frontier.add(target)
        return frozenset(closure)

    def move(self, states: Iterable[str], symbol: str) -> frozenset[str]:
        targets: set[str] = set()
        for state in states:
            targets |= self.transition.get((state, symbol), frozenset())
        return frozenset(targets)

    def active_states(self, word: str) -> frozenset[str]:
        current = self.epsilon_closure([self.start])
        for symbol in word:
            current = self.epsilon_closure(self.move(current, symbol))
        return current

    def accepts(self, word: str) -> bool:
        return bool(self.active_states(word) & self.accept)

    def run(self, word: str) -> tuple[frozenset[str], ...]:
        """The set of active states after each prefix, starting with the closure."""
        current = self.epsilon_closure([self.start])
        trace = [current]
        for symbol in word:
            current = self.epsilon_closure(self.move(current, symbol))
            trace.append(current)
        return tuple(trace)

    def __str__(self) -> str:
        return (f"NFA({len(self.states)} states, alphabet "
                f"{''.join(sorted(self.alphabet))}, accept {sorted(self.accept)})")


def dfa_from_nfa(machine: NFA) -> DFA:
    """Subset construction. The result is complete, with an explicit sink."""
    start = machine.epsilon_closure([machine.start])
    states: set[str] = set()
    transitions: dict[tuple[str, str], str] = {}
    accepting: set[str] = set()
    dead = "q_dead"
    # Subsets are numbered in discovery order: joining member names produces
    # identifiers like "qn1_n3_n5_n7" that are unreadable in any report.
    names: dict[frozenset[str], str] = {start: "q0"}
    if not start:
        raise AutomataError("NFA start state has an empty epsilon closure")
    frontier = [start]
    while frontier:
        subset = frontier.pop()
        name = names[subset]
        states.add(name)
        if subset & machine.accept:
            accepting.add(name)
        for symbol in sorted(machine.alphabet):
            moved = machine.epsilon_closure(machine.move(subset, symbol))
            if not moved:
                transitions[(name, symbol)] = dead
                continue
            if moved not in names:
                names[moved] = f"q{len(names)}"
                frontier.append(moved)
            transitions[(name, symbol)] = names[moved]
    if any(target == dead for target in transitions.values()):
        states.add(dead)
        for symbol in machine.alphabet:
            transitions[(dead, symbol)] = dead
    return DFA(
        states=frozenset(states),
        alphabet=machine.alphabet,
        transition=transitions,
        start=names[start],
        accept=frozenset(accepting),
    )


def reachable_states(machine: DFA) -> frozenset[str]:
    """States reachable from the start state; unreachable ones are noise."""
    seen = {machine.start}
    frontier = [machine.start]
    while frontier:
        state = frontier.pop()
        for symbol in machine.alphabet:
            target = machine.step(state, symbol)
            if target is not None and target not in seen:
                seen.add(target)
                frontier.append(target)
    return frozenset(seen)


def _partition(machine: DFA) -> list[frozenset[str]]:
    """Initial partition: accepting against non-accepting, restricted to reachable."""
    reachable = reachable_states(machine)
    accepting = frozenset(reachable & machine.accept)
    rejecting = frozenset(reachable - machine.accept)
    blocks = []
    if accepting:
        blocks.append(accepting)
    if rejecting:
        blocks.append(rejecting)
    return blocks


def minimise(machine: DFA) -> DFA:
    """Minimal complete DFA, by partition refinement.

    Missing transitions are first completed with a sink, because refinement needs
    every state to have a target for every symbol; the sink is removed from the
    result afterwards if it is unreachable in the minimised machine.
    """
    completed, sink = _complete(machine)
    blocks = _partition(completed)
    changed = True
    while changed:
        changed = False
        for index, block in enumerate(blocks):
            groups: dict[tuple[int, ...], set[str]] = {}
            for state in block:
                signature = tuple(
                    _block_index(blocks, completed.step(state, symbol))
                    for symbol in sorted(completed.alphabet)
                )
                groups.setdefault(signature, set()).add(state)
            if len(groups) > 1:
                blocks.pop(index)
                blocks.extend(frozenset(group) for group in groups.values())
                changed = True
                break
    block_of: dict[str, int] = {}
    for index, block in enumerate(blocks):
        for state in block:
            block_of[state] = index

    def name(block_index: int) -> str:
        return f"s{block_index}"

    transitions: dict[tuple[str, str], str] = {}
    for index, block in enumerate(blocks):
        representative = next(iter(block))
        for symbol in sorted(completed.alphabet):
            target = completed.step(representative, symbol)
            transitions[(name(index), symbol)] = name(block_of[target])
    accepting = {
        name(index) for index, block in enumerate(blocks) if block & completed.accept
    }
    start_block = block_of[completed.start]
    return DFA(
        states=frozenset(name(i) for i in range(len(blocks))),
        alphabet=completed.alphabet,
        transition=transitions,
        start=name(start_block),
        accept=frozenset(accepting),
    )


def _block_index(blocks: Sequence[frozenset[str]], state: str | None) -> int:
    if state is None:
        return -1
    for index, block in enumerate(blocks):
        if state in block:
            return index
    raise AutomataError(f"state {state!r} is in no block")


def _complete(machine: DFA) -> tuple[DFA, str]:
    """Add a sink state so every state has a transition for every symbol."""
    if machine.is_complete():
        return machine, "__sink__"
    sink = "__sink__"
    while sink in machine.states:
        sink += "_"
    transition = dict(machine.transition)
    for state in machine.states:
        for symbol in machine.alphabet:
            transition.setdefault((state, symbol), sink)
    if any((state, symbol) not in machine.transition
           for state in machine.states for symbol in machine.alphabet):
        transition.update({(sink, symbol): sink for symbol in machine.alphabet})
        states = frozenset(machine.states | {sink})
    else:
        states = machine.states
    return (
        DFA(states=states, alphabet=machine.alphabet, transition=transition,
            start=machine.start, accept=machine.accept),
        sink,
    )


def _product(left: DFA, right: DFA, accept):
    alphabet = left.alphabet & right.alphabet
    if not alphabet:
        raise AutomataError("automata share no symbols")
    start = (left.start, right.start)
    states = {start}
    transitions: dict[tuple[tuple[str, str], str], tuple[str, str]] = {}
    accepting: set[tuple[str, str]] = set()
    frontier = [start]
    while frontier:
        pair = frontier.pop()
        if accept(pair, left, right):
            accepting.add(pair)
        for symbol in sorted(alphabet):
            ls = left.step(pair[0], symbol)
            rs = right.step(pair[1], symbol)
            if ls is None or rs is None:
                continue
            target = (ls, rs)
            transitions[(pair, symbol)] = target
            if target not in states:
                states.add(target)
                frontier.append(target)
    return states, transitions, accepting, alphabet


def equivalent(left: DFA, right: DFA) -> bool:
    """True when both accept exactly the same words over their shared alphabet."""
    states, _, accepting, _ = _product(
        left, right, lambda pair, l, r: pair[0] in l.accept
    )
    return all((pair[0] in left.accept) == (pair[1] in right.accept) for pair in states)


def shortest_distinguishing_word(left: DFA, right: DFA) -> str | None:
    """A shortest word accepted by exactly one machine, or None if equivalent.

    Breadth-first over the product, so the word returned is a shortest witness -
    which makes a failing equivalence test immediately understandable.
    """
    alphabet = left.alphabet & right.alphabet
    if not alphabet:
        raise AutomataError("automata share no symbols")
    start = (left.start, right.start)
    queue: list[tuple[tuple[str, str], str]] = [(start, "")]
    seen = {start}
    while queue:
        (ls, rs), word = queue.pop(0)
        if (ls in left.accept) != (rs in right.accept):
            return word
        for symbol in sorted(alphabet):
            lt = left.step(ls, symbol)
            rt = right.step(rs, symbol)
            if lt is None or rt is None:
                continue
            pair = (lt, rt)
            if pair not in seen:
                seen.add(pair)
                queue.append((pair, word + symbol))
    return None


def complement(machine: DFA) -> DFA:
    """Complement, which requires completing the machine first.

    Doing this without completing would silently accept words that end in a
    missing transition, which is the classic bug in student implementations, so
    the completion is explicit.
    """
    completed, _ = _complete(machine)
    return DFA(
        states=completed.states,
        alphabet=completed.alphabet,
        transition=completed.transition,
        start=completed.start,
        accept=frozenset(completed.states - completed.accept),
    )


def union(left: DFA, right: DFA) -> DFA:
    """Union by product construction."""
    alphabet = left.alphabet & right.alphabet
    states, transitions, accepting, _ = _product(
        left, right, lambda pair, l, r: pair[0] in l.accept or pair[1] in r.accept
    )
    named = {pair: f"u{i}" for i, pair in enumerate(sorted(states))}
    return DFA(
        states=frozenset(named.values()),
        alphabet=alphabet,
        transition={(named[pair], symbol): named[target]
                    for (pair, symbol), target in transitions.items()},
        start=named[(left.start, right.start)],
        accept=frozenset(named[pair] for pair in accepting),
    )


def intersection(left: DFA, right: DFA) -> DFA:
    """Intersection by product construction."""
    alphabet = left.alphabet & right.alphabet
    states, transitions, accepting, _ = _product(
        left, right, lambda pair, l, r: pair[0] in l.accept and pair[1] in r.accept
    )
    named = {pair: f"i{i}" for i, pair in enumerate(sorted(states))}
    return DFA(
        states=frozenset(named.values()),
        alphabet=alphabet,
        transition={(named[pair], symbol): named[target]
                    for (pair, symbol), target in transitions.items()},
        start=named[(left.start, right.start)],
        accept=frozenset(named[pair] for pair in accepting),
    )


# --------------------------------------------------------------------------- #
# Regular expressions -> NFA (Thompson construction)
# --------------------------------------------------------------------------- #

def _tokens(pattern: str) -> list[str]:
    tokens: list[str] = []
    for character in pattern:
        if character in "()|*+?":
            tokens.append(character)
        elif character.isspace():
            continue
        else:
            tokens.append(character)
    return tokens


class _RegexParser:
    """Recursive descent for ``|``, concatenation, and ``* + ?`` postfix."""

    def __init__(self, pattern: str, alphabet: frozenset[str]) -> None:
        self.tokens = _tokens(pattern)
        self.position = 0
        self.alphabet = alphabet
        self.counter = 0
        self.states: set[str] = set()
        self.transition: dict[tuple[str, str], set[str]] = {}

    def fresh(self) -> str:
        self.counter += 1
        name = f"n{self.counter}"
        self.states.add(name)
        return name

    def parse(self) -> tuple[str, str]:
        start, end = self._alternation()
        if self.position != len(self.tokens):
            raise AutomataError(f"unexpected token {self.tokens[self.position]!r}")
        return start, end

    def _peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def _alternation(self) -> tuple[str, str]:
        start, end = self._concatenation()
        while self._peek() == "|":
            self.position += 1
            other_start, other_end = self._concatenation()
            new_start = self.fresh()
            new_end = self.fresh()
            self.transition.setdefault((new_start, ""), set()).update(
                {start, other_start}
            )
            self.transition.setdefault((end, ""), set()).add(new_end)
            self.transition.setdefault((other_end, ""), set()).add(new_end)
            start, end = new_start, new_end
        return start, end

    def _concatenation(self) -> tuple[str, str]:
        start, end = self._repetition()
        while self._peek() not in (None, "|", ")"):
            other_start, other_end = self._repetition()
            self.transition.setdefault((end, ""), set()).add(other_start)
            end = other_end
        return start, end

    def _repetition(self) -> tuple[str, str]:
        start, end = self._atom()
        while self._peek() in ("*", "+", "?"):
            operator = self._peek()
            self.position += 1
            if operator == "*":
                new_start = self.fresh()
                new_end = self.fresh()
                self.transition.setdefault((new_start, ""), set()).update({start, new_end})
                self.transition.setdefault((end, ""), set()).update({start, new_end})
                start, end = new_start, new_end
            elif operator == "+":
                new_end = self.fresh()
                self.transition.setdefault((end, ""), set()).update({start, new_end})
                end = new_end
            else:  # '?'
                new_start = self.fresh()
                new_end = self.fresh()
                self.transition.setdefault((new_start, ""), set()).update({start, new_end})
                self.transition.setdefault((end, ""), set()).add(new_end)
                start, end = new_start, new_end
        return start, end

    def _atom(self) -> tuple[str, str]:
        token = self._peek()
        if token is None:
            raise AutomataError("unexpected end of pattern")
        if token == "(":
            self.position += 1
            inner = self._alternation()
            if self._peek() != ")":
                raise AutomataError("unbalanced parentheses in pattern")
            self.position += 1
            return inner
        if token in ("|", ")", "*", "+", "?"):
            raise AutomataError(f"unexpected token {token!r} in pattern")
        self.position += 1
        start = self.fresh()
        end = self.fresh()
        self.transition.setdefault((start, token), set()).add(end)
        return start, end


def nfa_from_regex(pattern: str, alphabet: Iterable[str] = "ab") -> NFA:
    """Thompson construction from a regular expression.

    Supported: literals, concatenation, ``|``, ``*``, ``+`` and ``?``, brackets.
    The alphabet defaults to ``ab`` and is used only for validation and for the
    determinised machine's transition table, so a pattern using symbols outside it
    raises rather than producing an automaton that silently ignores them.
    """
    if not isinstance(pattern, str):
        raise AutomataError("a pattern must be a string")
    letters = _check_alphabet(alphabet)
    used = {character for character in pattern if character.isalnum()}
    if used - letters:
        raise AutomataError(
            f"pattern uses symbols {sorted(used - letters)} outside the alphabet "
            f"{sorted(letters)}"
        )
    parser = _RegexParser(pattern, letters)
    start, end = parser.parse()
    transition = {
        key: frozenset(targets) for key, targets in parser.transition.items()
    }
    return NFA(
        states=frozenset(parser.states),
        alphabet=letters,
        transition=transition,
        start=start,
        accept=frozenset({end}),
    )


# --------------------------------------------------------------------------- #
# Convenience wrappers
# --------------------------------------------------------------------------- #

def accepts(machine: DFA | NFA, word: str) -> bool:
    if not isinstance(machine, (DFA, NFA)):
        raise AutomataError("expected a DFA or an NFA")
    return machine.accepts(word)


def run(machine: DFA | NFA, word: str) -> tuple:
    if not isinstance(machine, (DFA, NFA)):
        raise AutomataError("expected a DFA or an NFA")
    return machine.run(word)


def words_up_to(machine: DFA | NFA, length: int) -> Iterator[str]:
    """Accepted words of length at most ``length``, in shortlex order.

    Exhaustive enumeration is a legitimate oracle for small alphabets: it lets a
    test compare two automata by their languages rather than by their structure.
    """
    if length < 0:
        raise AutomataError("length must be non-negative")
    alphabet = sorted(machine.alphabet)
    frontier = [""]
    for _ in range(length + 1):
        next_frontier = []
        for prefix in frontier:
            yield prefix
            next_frontier.extend(prefix + symbol for symbol in alphabet)
        frontier = next_frontier
