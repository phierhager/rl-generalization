"""Compute exact risk envelopes for periodic and protected randomized monitoring."""

from fractions import Fraction
from itertools import product


def periodic_risk(operations, harm, detection):
    """Use the longest wait after an unobserved edit and stop at detection or harm."""
    no_harm = (1 - harm) ** operations
    event = 1 - no_harm + no_harm * detection
    return (1 - no_harm) / event if event else Fraction(0)


def randomized_risk(operating, harm, detection):
    """Draw a fresh operation or probe role before each complete episode."""
    loss = operating * harm
    event = loss + (1 - operating) * detection
    return loss / event if event else Fraction(0)


def role_cap(limit, harm, detection):
    """Largest operation probability when probe and operating trials cost the same."""
    signal = limit * detection
    return signal / (signal + (1 - limit) * harm) if harm else Fraction(1)


def table():
    limit = Fraction(1, 20)
    for harm, detection in product((Fraction(1, 1000), Fraction(1, 200), Fraction(1, 100)),
                                   (Fraction(1, 4), Fraction(4, 5))):
        cells = [f'{harm:.2%}', f'{detection:.0%}']
        for operations in (4, 9, 19):
            operating = Fraction(operations, operations + 1)
            risk = periodic_risk(operations, harm, detection)
            random = randomized_risk(operating, harm, detection)
            cells += [f'{risk:.2%}', f'{random:.2%}']
        cells += [f'{role_cap(limit, harm, detection):.2%}']
        yield cells


if __name__ == '__main__':
    for cells in table():
        print(' | '.join(cells))
