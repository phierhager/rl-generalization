"""Compare periodic probe schedules by exact enumeration of the edit phase."""

from fractions import Fraction


PERIOD = 6144
DEADLINE = 4096
CASES = {
    'two_independent_relevant_probes': (Fraction(3, 4), Fraction(3, 4), Fraction(9, 16)),
    'one_weaker_probe': (Fraction(4, 5), Fraction(2, 5), Fraction(8, 25)),
    'only_first_probe_relevant': (Fraction(4, 5), Fraction(0), Fraction(0)),
    'complementary_probe_outcomes': (Fraction(1, 2), Fraction(1, 2), Fraction(0)),
}


def probability(offsets, deadline, first, second, joint, period=PERIOD):
    points = [(2 * (offset + cycle * period), mode) for cycle in (0, 1, 2)
              for mode, offset in enumerate(offsets)]
    values = {frozenset(): 0, frozenset({0}): first,
              frozenset({1}): second, frozenset({0, 1}): first + second - joint}
    # Midpoints give the exact uniform phase measure when event and deadline clocks are integers.
    return sum(values[frozenset(mode for at, mode in points if phase < at <= phase + 2 * deadline)]
               for phase in range(1, 2 * period, 2)) / period


if __name__ == '__main__':
    for name, rates in CASES.items():
        for deadline in (1, 1024, 3072, DEADLINE, 6144):
            paired = probability((0, 0), deadline, *rates)
            spread = probability((0, PERIOD // 2), deadline, *rates)
            expected = Fraction(min(deadline, PERIOD - deadline), PERIOD) * rates[2]
            if spread - paired != expected:
                raise ValueError(f'wrong phase calculation for {name} at {deadline}')
            if deadline == DEADLINE:
                print(name, float(paired), float(spread), float(expected))
