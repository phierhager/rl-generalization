"""Plan simultaneous operational-risk precision under an ideal pre-action reading."""

import argparse
from pathlib import Path

from scipy.stats import binom

from confirmatory.study import write_csv
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY
from wide_transfer.predictable_roles import bound
from wide_transfer.reset_role_schedule import ARMS, HIGH_PROBABILITY
from wide_transfer.study import ALPHA_HARM
from wide_transfer.triggered_audit_transfer import PHASES


def risk_upper(draws, low_loss_draws, tail):
    """The registered estimator faced with at most one low-role loss per draw."""
    losses = [()] * (draws - low_loss_draws) + [(LIVE_PROBABILITY,)] * low_loss_draws
    return bound(losses, HIGH_PROBABILITY, 2, tail).upper


def largest_passing_count(draws, tail, risk=.05):
    """Use monotonicity in the number of low-role losses to find the exact count."""
    if type(draws) is not int or draws < 1:
        raise ValueError("provide a positive fixed number of independent draws")
    lower, upper = -1, draws
    while lower < upper:
        middle = (lower + upper + 1) // 2
        if risk_upper(draws, middle, tail) <= risk:
            lower = middle
        else:
            upper = middle - 1
    return lower


def report(output):
    tail = ALPHA_HARM / (6 * len(ARMS) * len(PHASES) * 18)
    records = []
    for draws in (256, 272, 288, 304, 320, 352, 384, 432):
        passing = largest_passing_count(draws, tail)
        for prevalence in (0., .25, .50, .75, 1.):
            records.append(dict(draws=draws, tail=tail, hazard_prevalence=prevalence,
                                max_passing_low_role_loss_draws=passing,
                                true_operational_harm=LIVE_PROBABILITY * prevalence,
                                upper_at_expected_low_role_losses=risk_upper(draws, round(draws * prevalence), tail),
                                power=float(binom.cdf(passing, draws, prevalence))))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)
