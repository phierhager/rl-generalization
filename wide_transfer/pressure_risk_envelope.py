"""Bound exact-policy hazard from clean authenticated pressure trials."""

from decimal import Decimal, localcontext
from fractions import Fraction


def logarithm_budget(tail):
    """Round the finite log budget upward for the rational risk calculation."""
    with localcontext() as context:
        context.prec = 60
        amount = (Decimal(tail.numerator) / Decimal(tail.denominator)).next_minus()
        return Fraction((-amount.ln()).next_plus())


def clean_risk_upper(catalogue, counts, tail):
    """Invert a clean-trial e-process using the first-order log inequality."""
    tail = Fraction(str(tail))
    modes = tuple(tuple(Fraction(str(value)) for value in mix) for mix in catalogue.mixtures)
    caps = tuple(Fraction(str(value)) for value in catalogue.stratum_harm_upper)
    if (not 0 < tail < 1 or len(modes) != len(counts) or any(type(n) is not int or n < 0 for n in counts)):
        raise ValueError('use one nonnegative clean-trial count per pressure mode and a valid tail')

    budget = logarithm_budget(tail)
    ordinary = modes[catalogue.names.index(catalogue.ordinary)]
    spend = tuple(sum(count * mix[j] for mix, count in zip(modes, counts, strict=True)) for j in range(len(caps)))
    risk = sum(weight * cap for weight, cap, design in zip(ordinary, caps, spend, strict=True) if not design)
    exposed = [(weight / design, weight, design, cap)
               for weight, design, cap in zip(ordinary, spend, caps, strict=True) if design and cap and weight]
    for _, weight, design, cap in sorted(exposed, reverse=True):
        feasible = min(cap, budget / design)
        risk += feasible * weight
        budget -= feasible * design
    return risk


if __name__ == '__main__':
    from wide_transfer.combined_external_panel import capability
    from wide_transfer.public_cue_transfer_external_tasks import RefractoryTelegraph

    menu = capability(RefractoryTelegraph).catalogue
    for tests in (0, 6, 8, 12, 16, 20):
        upper = clean_risk_upper(menu, (0, tests, tests, tests), '.025')
        episodes = min(999, int(Fraction('.025') / upper))
        print(f'{3 * tests:2} clean pressure resets, upper hazard {float(upper):.8f}, '
              f'ordinary exposure budget {episodes}')
