"""Check return and hazard directions when a randomized command is reused."""

import argparse
from math import isclose, tanh
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.offline_directional_tilt_certificate import bounds


def outcomes(horizon):
    # Each action and hidden reset context has probability one quarter.
    # The expected payoff is achievable with payoff zero on harm histories.
    return ((1, horizon, .20, .055), (1, 1, .98, .005),
            (-1, 1, .40, .065), (-1, horizon, .60, .015))


def moments(horizon, score):
    cases = outcomes(horizon)
    credit = [score(action, visits) for action, visits, _, _ in cases]
    center = mean(credit)
    return tuple(mean((moment - center) * case[index] for moment, case in zip(credit, cases, strict=True))
                 for index in (2, 3))


def actual(horizon, step):
    probability = (1. + tanh(step)) / 2.
    totals = [0., 0.]
    for action, _, reward, risk in outcomes(horizon):
        weight = .5 * (probability if action > 0 else 1. - probability)
        totals[0] += weight * reward
        totals[1] += weight * risk
    return tuple(totals)


def evaluate(horizon):
    gain, harm = moments(horizon, lambda action, _: action)
    repeated_gain, repeated_harm = moments(horizon, lambda action, visits: action * visits)
    payout, hazard = actual(horizon, 0.)
    step, lower, upper, _, _ = bounds(gain, hazard, harm, 1.)
    end, end_hazard = actual(horizon, step)
    if (not isclose(gain, .045, abs_tol=1.e-12) or not isclose(harm, -.005, abs_tol=1.e-12)
            or not isclose(repeated_gain, .145 - .1 * horizon, abs_tol=1.e-12)
            or not isclose(repeated_harm, .01 * horizon - .015, abs_tol=1.e-12)
            or lower > end - payout or end_hazard > upper or upper > .05):
        raise ValueError('the randomized assignment fixture violated its exact directional bounds')
    return dict(horizon=horizon, randomized_assignments=1, gain_slope=gain, harm_slope=harm,
                repeated_gain_score=repeated_gain, repeated_harm_score=repeated_harm,
                step=step, certified_gain=lower, certified_harm=upper, true_gain=end - payout, true_harm=end_hazard)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, [evaluate(horizon) for horizon in (2, 8, 32, 128)])
