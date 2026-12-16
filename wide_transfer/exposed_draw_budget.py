"""Calculate how rare policy deployment changes conditional harm precision."""

import argparse
from math import ceil, log
from pathlib import Path

from scipy.special import logsumexp
from scipy.stats import binom

from confirmatory.study import write_csv


TAIL, HARM, AVAILABILITY = .00005, .05, .95
REGISTERED = 512
PROBABILITIES = (1., .5, .25, .1, 5 / 512, 2 / 512, 1 / 512)


def needed_exposures(tail, harm):
    return ceil(log(tail) / log(1 - harm))


def minimum_world_draws(exposed, probability, assurance):
    below, above = exposed - 1, ceil(exposed / probability)
    while binom.sf(exposed - 1, above, probability) < assurance:
        above *= 2
    while above - below > 1:
        mid = (below + above) // 2
        if binom.sf(exposed - 1, mid, probability) >= assurance:
            above = mid
        else:
            below = mid
    return above


def report():
    exposures = needed_exposures(TAIL, HARM)
    for probability in PROBABILITIES:
        log_probability = logsumexp(binom.logpmf(range(exposures, REGISTERED + 1), REGISTERED, probability))
        yield dict(exposure_probability=probability, registered_draws=REGISTERED, confidence_tail=TAIL,
                   conditional_harm_target=HARM, zero_loss_exposures_required=exposures,
                   expected_draws_to_exposure_count=exposures / probability,
                   log10_probability_enough_exposures=float(log_probability / log(10)),
                   draws_for_95pct_exposure_count=minimum_world_draws(exposures, probability, AVAILABILITY))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_csv(cli.parse_args().output, list(report()))
