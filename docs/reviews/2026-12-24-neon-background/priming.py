"""Pure checks for a decoded pair of quartets. No timing or schedule generation."""

from fractions import Fraction
from typing import NamedTuple


class Work(NamedTuple):
    file_id: str
    loop_pc: int
    visits: int


class Batch(NamedTuple):
    ordinal: int
    kind: str
    label: str
    work: Work


def check_condition(rows, *, start, first_order, expected):
    """One process/job/input group, in observed order. Expectations come from the plan."""
    if len(rows) != 12 or first_order not in ("ABBA", "BAAB"):
        raise ValueError("expected two complete quartets and their four full primes")
    if set(expected) != {"A", "B"} or expected["A"].file_id == expected["B"].file_id:
        raise ValueError("expected two distinct physical files")
    if any(w.visits <= 0 or w.loop_pc <= 0 or not w.file_id for w in expected.values()):
        raise ValueError("missing work, loop or file identity")

    for i, row in enumerate(rows):
        if (row.ordinal != start + i or row.label not in expected
                or expected[row.label] != row.work):
            raise ValueError(f"wrong ordinal or physical work at row {i}")
        if row.kind != ("prime" if i % 6 < 2 else "scored"):
            raise ValueError(f"wrong phase at row {i}")

    second_order = "BAAB" if first_order == "ABBA" else "ABBA"
    for j, order in ((0, first_order), (6, second_order)):
        other, lead = rows[j:j+2]
        scored = "".join(r.label for r in rows[j+2:j+6])
        if scored != order or (other.label, lead.label) != (order[1], order[0]):
            raise ValueError(f"wrong prime or score order at row {j}")


def slow_share(pairs):
    """Share of ordered, equal-work integer duration pairs with first > 1.04 × second."""
    slow = total = 0
    for a, b in pairs:
        if type(a) is not int or type(b) is not int or min(a, b) <= 0:
            raise ValueError("expected positive integer durations")
        slow += 25 * a > 26 * b
        total += 1
    if not total:
        raise ValueError("no eligible pairs")
    return Fraction(slow, total)


def scored_excess(conditions, files):
    """Q from chronological pairs of scored quartets, each with four (file, ns) rows."""
    first_pairs, second_pairs = [], []
    for first, second in conditions:
        for scores, pairs in ((first, first_pairs), (second, second_pairs)):
            (f1, _), (f2, t2), (f3, t3), (f4, _) = scores
            if f1 != f4 or f2 != f3 or f1 == f2:
                raise ValueError("expected two files in mirrored score order")
            if f2 in files:
                pairs.append((t2, t3))
    return slow_share(first_pairs) - slow_share(second_pairs)
