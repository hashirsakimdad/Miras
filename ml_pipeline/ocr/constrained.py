"""CTC decoding held to the shape a register field must have: a khewat number is digits, a share is a fraction.

Greedy decoding picks the most likely class in each frame on its own, so the slash of ``1/32`` read as a ``1``
came out as ``1132``: digits only, the wrong number, and nothing in the text says so. Here the decoder searches
for the most likely CTC path whose text fits a small pattern (a finite automaton over character classes), with
the standard CTC rules: a blank may sit anywhere, a letter may last several frames, and the same letter twice
needs a blank between.

The model's probabilities are not changed. A letter the pattern forces in scores its own (low) probability, so
a forced reading has a low confidence and goes to the clerk like any other doubtful cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DIGITS = frozenset("0123456789")


@dataclass(frozen=True)
class Pattern:
    """A finite automaton: ``edges[s]`` lists ``(characters, next state)``; ``accept`` holds the end states.

    Characters are given as text, after ``normalize_label`` (ASCII digits). State 0 is the start.
    """

    name: str
    edges: tuple[tuple[tuple[frozenset[str], int], ...], ...]
    accept: frozenset[int]


def _number(name: str, seps: str) -> Pattern:
    """Digits, optionally more digit groups joined by one of ``seps`` (``245``, ``245/1``, ``245/1/2``)."""
    d = DIGITS
    return Pattern(
        name,
        edges=(
            ((d, 1),),  # start: a digit
            ((d, 1), (frozenset(seps), 2)),  # in a digit group
            ((d, 1),),  # after a separator: a digit
        ),
        accept=frozenset({1}),
    )


# Khewat, khatooni and khasra numbers: 245, 245/1, 245/1/2.
NUMBER = _number("number", "/")
# One part of an area (kanal, marla or sarsahi): 4, 12, 4.5.
AREA_PART = _number("area_part", ".")


def share_pattern(other: frozenset[str]) -> Pattern:
    """A fraction ``a/b`` with any words around it (``حصہ 1/32``), or a whole share ``1``.

    ``other`` is every character that is neither a digit nor ``/`` (letters, space, marks).
    """
    d, slash = DIGITS, frozenset("/")
    one = frozenset("1")
    return Pattern(
        "share",
        edges=(
            ((other, 0), (d, 1), (one, 4)),  # words before the number
            ((d, 1), (slash, 2)),  # numerator
            ((d, 3),),  # after the slash
            ((d, 3), (other, 5)),  # denominator, then words may follow
            ((other, 5),),  # a whole share "1", then words may follow
            ((other, 5),),  # words after the number
        ),
        accept=frozenset({3, 4, 5}),
    )


def constrained_decode(log_probs: np.ndarray, chars: list[str], pattern: Pattern) -> list[int] | None:
    """The most likely CTC frame labelling whose text the pattern accepts: one class index per frame (0 = blank).

    ``log_probs``: ``[T, C]`` log probabilities, class 0 the blank; ``chars[i]`` is class ``i``'s character.
    Returns ``None`` when no labelling of these frames fits (too few frames for the pattern).
    """
    T, C = log_probs.shape
    n = len(pattern.edges)
    neg = -np.inf
    # For each automaton edge: which classes it takes, as a mask over the C classes.
    edges = [
        [(np.array([c in chars_ for c in chars], dtype=bool), dst) for chars_, dst in out] for out in pattern.edges
    ]
    # score[s, k]: best log score of a path in automaton state s whose current frame label is k (0 = blank).
    score = np.full((n, C), neg)
    score[0, 0] = 0.0  # before the first frame: start state, as if after a blank
    src_state = np.zeros((T, n, C), dtype=np.int16)
    src_label = np.zeros((T, n, C), dtype=np.int32)
    cls = np.arange(C)
    for t in range(T):
        lp = log_probs[t]
        new = np.full((n, C), neg)
        bs = np.zeros((n, C), dtype=np.int16)
        bl = np.zeros((n, C), dtype=np.int32)
        for s in range(n):
            row = score[s]
            if not np.isfinite(row).any():
                continue
            # Blank: from any label in the same state.
            k = int(np.argmax(row))
            if row[k] + lp[0] > new[s, 0]:
                new[s, 0], bs[s, 0], bl[s, 0] = row[k] + lp[0], s, k
            # The same letter goes on (no new character).
            keep = row + lp
            keep[0] = neg
            better = keep > new[s]
            new[s][better], bs[s][better], bl[s][better] = keep[better], s, cls[better]
            # A new character along an edge: from the best label that is not that same character.
            order = np.argsort(row)[::-1]
            k1, k2 = int(order[0]), int(order[1]) if C > 1 else int(order[0])
            prev = np.where(cls == k1, row[k2], row[k1])
            prev_label = np.where(cls == k1, k2, k1)
            for mask, dst in edges[s]:
                cand = np.where(mask, prev + lp, neg)
                cand[0] = neg
                better = cand > new[dst]
                new[dst][better], bs[dst][better], bl[dst][better] = cand[better], s, prev_label[better]
        score, src_state[t], src_label[t] = new, bs, bl
    best, end = neg, None
    for s in pattern.accept:
        k = int(np.argmax(score[s]))
        if score[s, k] > best:
            best, end = score[s, k], (s, k)
    if end is None or not np.isfinite(best):
        return None
    labels = [0] * T
    s, k = end
    for t in range(T - 1, -1, -1):
        labels[t] = k
        s, k = int(src_state[t, s, k]), int(src_label[t, s, k])
    return labels
