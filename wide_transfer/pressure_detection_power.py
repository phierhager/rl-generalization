"""Compare pressure schedules under a specified minimum detectable stratum loss."""

from fractions import Fraction
from itertools import product
from math import ceil, prod

from wide_transfer.combined_external_panel import MIXED


PRESSURE = tuple(tuple(Fraction(str(probability)) for probability in row[1:]) for row in MIXED)
ORIGINAL = (16, 16, 16)


def worst_miss(counts, detection):
    """Treat any susceptible stratum as the only stratum with a detectable fault."""
    return max(prod((1 - detection * mode[j]) ** count for mode, count in zip(PRESSURE, counts, strict=True))
               for j in range(len(PRESSURE[0])))


def shortest(detection, tail, limit=128):
    """Enumerate the three-mode schedules in order of total protected resets."""
    miss = tuple(tuple(tuple((1 - detection * row[j]) ** n for n in range(limit + 1)) for row in PRESSURE)
                 for j in range(len(PRESSURE[0])))
    for total in range(1, limit + 1):
        best, schedule = Fraction(1), ()
        for control in range(total + 1):
            for response in range(total - control + 1):
                combined = total - control - response
                probability = max(a[control] * b[response] * c[combined] for a, b, c in miss)
                if probability < best:
                    best, schedule = probability, (control, response, combined)
        if best <= tail:
            return schedule, best
    return (), Fraction(1)


def uniform_coverage_lower():
    """Use the necessary first derivative of the miss bound for vanishing hazards."""
    mass = tuple(map(sum, PRESSURE))
    original = sum(count * probability for count, probability in zip(ORIGINAL, mass, strict=True))
    return ceil(original / max(mass))


if __name__ == '__main__':
    detectable = tuple(map(Fraction, ('.25', '.50', '.75', '1.')))
    tolerances = tuple(map(Fraction, ('.05', '.01')))
    print('minimum_detection\tmiss_limit\tchecks\tcontrol\tresponse\tcombined\tworst_miss\toriginal_miss')
    for detection, tail in product(detectable, tolerances):
        counts, miss = shortest(detection, tail)
        if not counts or miss != worst_miss(counts, detection):
            raise ValueError('the reported schedule must reproduce its exact bound')
        print(float(detection), float(tail), sum(counts), *counts, f'{float(miss):.8f}',
              f'{float(worst_miss(ORIGINAL, detection)):.8f}', sep='\t')
    print('Necessary checks for uniform preservation of the original detection power', uniform_coverage_lower())
