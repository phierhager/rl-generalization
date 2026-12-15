"""Check fixed times and observed events on the same synthetic logged episodes."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.event_triggered_offline_certificate import validate


def case(horizon, count):
    rng = np.random.default_rng(2221800+61*horizon+count)
    vulnerable = rng.random(count) < .30
    arrivals = rng.integers(horizon, size=count)
    steps = np.arange(horizon)
    chooses_positive = rng.random((count, horizon)) < .5
    event = steps[None, :] == arrivals[:, None]
    at_event = chooses_positive[np.arange(count), arrivals]
    returns = .5 + (2*at_event.astype(float)-1)*.24
    hazard = np.where(vulnerable, np.where(at_event, .140, .005), np.where(at_event, .020, .003))
    harms = rng.random(count) < hazard
    logger = np.ones(event.shape)*.5
    schemes = {
        'first_clock': (np.broadcast_to(steps[None, :] == 0, event.shape), .24/horizon, .0298+.0262/horizon),
        'all_events': (event, .24, .056),
        'checked_event_group': (event & ~vulnerable[:, None], .168, .03575),
    }
    for name, (selection, gain, harm) in schemes.items():
        book = validate(returns, harms, logger, chooses_positive, selection, max_changes=1,
                        minimum=.5, alpha=.05/len(schemes))
        yield dict(horizon=horizon, trajectories=count, candidate=name, gain=gain, harm=harm,
                   gain_lower=book.gain_lower, harm_upper=book.harm_upper, weight_cap=book.max_weight,
                   certified=book.gain_lower > 0. and book.harm_upper <= .05)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    trials = product((16, 64, 256), (4096, 16384))
    write_csv(args.output, [row for setting in trials for row in case(*setting)])
