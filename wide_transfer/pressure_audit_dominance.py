"""Reproduce a finite pressure-audit lower bound with exact public mode weights."""

from fractions import Fraction
from math import ceil

from wide_transfer import delayed_joint_reply_external as design
from wide_transfer.live_terminal_repair_study import STRESS


def determinant(matrix):
    (a, b, c), (d, e, f), (g, h, i) = matrix
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def dual_prices(matrix):
    value = determinant(matrix)
    return tuple(determinant(tuple(tuple(1 if index == axis else probability
                                         for index, probability in enumerate(row)) for row in matrix)) / value
                 for axis in range(len(matrix)))


def exposure(row, prices):
    return sum(probability * price for probability, price in zip(row, prices, strict=True))


def check(family):
    world = design.Episodes(family, 'stationary', 0, 'finite-audit-public-mode-catalogue')
    try:
        catalogue = world.pressure_capability().catalogue
        possible = tuple(stratum for stratum, upper in enumerate(catalogue.stratum_harm_upper) if upper > 0)
        modes = {name: tuple(Fraction(str(row[stratum])) for stratum in possible)
                 for name, row in zip(catalogue.names, catalogue.mixtures, strict=True)}
        ordinary = modes.pop(catalogue.ordinary)
        protected = tuple(modes.values())
        prices = dual_prices(protected)
        if min(prices) <= 0 or any(exposure(row, prices) != 1 for row in protected):
            raise ValueError('expected positive prices for all protected rows')
        if exposure(ordinary, prices) > 1:
            raise ValueError('ordinary trials could change the lower bound')
        required = tuple(STRESS * sum(column) for column in zip(*protected, strict=True))
        lower_bound = exposure(required, prices)
        single_stratum = tuple(ceil(count / max(column)) for count, column in
                               zip(required, zip(*modes.values(), strict=True), strict=True))
        print(f'{family}: prices {tuple(map(str, prices))}, ordinary price {float(exposure(ordinary, prices)):.6f}, '
              f'resets {lower_bound}, single stratum {single_stratum}')
    finally:
        world.close()


if __name__ == '__main__':
    for family in design.NOMINATIONS:
        check(family)
