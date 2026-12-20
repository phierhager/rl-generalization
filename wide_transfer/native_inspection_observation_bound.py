"""Enumerate the value of the native inspection task's report-revealing intervention."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.live_serial_readout_transfer_external_tasks import sheriff_values


def bounds():
    prior_bids = range(4)
    prior_feedback = range(2)
    for player, last in product((0, 1), range(4)):
        rewards = []
        for cargo in range(4):
            observed = tuple(result[player] for result in sheriff_values(cargo, (0, 0, last), (0, 0)))
            for first, second, above, below in product(prior_bids, prior_bids, prior_feedback, prior_feedback):
                values = sheriff_values(cargo, (first, second, last), (above, below))
                if tuple(result[player] for result in values) != observed:
                    raise ValueError('earlier native feedback affects the payoff after matching on the final bid')
            rewards.append(tuple(1. if value == max(observed) else .14 for value in observed))
        choices = [mean(scores) for scores in zip(*rewards, strict=True)]
        yield dict(player=player, final_bid=last, mean_release=choices[0], mean_inspect=choices[1],
                   reactive_bound=max(choices), full_report_bound=mean(max(row) for row in rewards))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(bounds()))
