"""Sharp protected-query frontiers when each terminal probe tests one goal."""

import argparse
from dataclasses import dataclass
from itertools import product
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv


@dataclass(frozen=True)
class Frontier:
    gain: float
    released: float
    harm: float


def balanced_misses(worlds, probes, miss):
    batches, extra = divmod(probes, worlds)
    return (worlds - extra) * miss ** batches + extra * miss ** (batches + 1)


def frontier(worlds, probes, success, wrong_cost=.25, risk=.05):
    """Maximize worst-world gain with harm conditional on a nonreference release.

    Each wrong terminal probe gives a negative readout. Each correct probe gives
    an independent positive readout with the stated probability. A positive
    response identifies the sole improving policy. Probes themselves are safe.
    """
    if (type(worlds) is not int or worlds < 2 or type(probes) is not int or probes < 0
            or not 0 < success <= 1 or not 0 <= wrong_cost <= 1 or not 0 <= risk < 1):
        raise ValueError('provide at least two worlds, a fixed probe budget and bounded returns and risk')
    miss = 1 - success
    discovered = 1 - balanced_misses(worlds, probes, miss) / worlds
    guess_harm = balanced_misses(worlds - 1, probes, miss) / worlds
    guess_gain = 1 - (1 + wrong_cost) * guess_harm
    if guess_gain <= discovered:
        return Frontier(discovered, discovered, 0.)
    excess = guess_harm - risk * (1 - discovered)
    guess_fraction = min(1., risk * discovered / excess) if excess > 0 else 1.
    return Frontier(discovered + guess_fraction * (guess_gain - discovered),
                    discovered + guess_fraction * (1 - discovered), guess_fraction * guess_harm)


def queries_for_gain(worlds, success, target):
    if not 0 < target < 1:
        raise ValueError('the finite probe target must lie strictly between zero and the oracle gain')
    if frontier(worlds, 0, success).gain >= target:
        return 0
    low, high = 0, 1
    while frontier(worlds, high, success).gain < target:
        low, high = high, 2 * high
    while low + 1 < high:
        middle = (low + high) // 2
        if frontier(worlds, middle, success).gain >= target:
            high = middle
        else:
            low = middle
    return high


def membership_queries(worlds, success, risk=.05):
    """A sufficient budget if protected queries can test membership of any subset."""
    decisions = (worlds - 1).bit_length()
    repeats = 1 if success == 1 else ceil(log(risk / decisions) / log1p(-success))
    return decisions * repeats


def rows():
    for worlds, success in product((16, 64, 256), (1., .5, .1)):
        for target in (.80, .90):
            probes = queries_for_gain(worlds, success, target)
            point = frontier(worlds, probes, success)
            yield dict(worlds=worlds, true_probe_success=success, gain_target=target,
                       minimum_single_goal_probes=probes, certified_gain=point.gain,
                       deployment_probability=point.released, marginal_harm=point.harm,
                       conditional_harm=point.harm / point.released,
                       sufficient_balanced_subset_probes=membership_queries(worlds, success))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    write_csv(parser.parse_args().output, list(rows()))
