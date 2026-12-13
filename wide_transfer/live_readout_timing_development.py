"""Measure whether a targeted timing check replaces cold rediscovery after an edit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import live_readout_decision_development as live
from wide_transfer import readout_timing_repair as timing


DRAWS = tuple(range(1971700, 1971704))
PREDICTIVE, COMPARED = live.ARMS
BASE_RUN = live.run
ARMS = 'cold_readout', 'timing_repair'


def verify_attempt(attempt, cap, floor, seed):
    fitted = attempt['fitted']
    resets = fitted.get('timing_resets')
    if resets is None:
        return
    (original, empty), *decisions = fitted['timing_original_rule']
    roles = tuple(readout.Role(*code) for code in original[2])
    order = timing.assignment(len(roles), seed)
    charge = sum(row[2] for row in resets)
    if (not 0 < len(resets) <= len(order) or charge != fitted['timing_charge']
            or charge > attempt['audit']['start']-attempt['start']):
        raise ValueError('timing checks must appear in the metered fit')
    arrivals = [[] for _ in roles]
    status = None
    for position, (active, raw, used, valid, measured) in enumerate(resets):
        if (active != order[position] or not 1 <= used <= cap or type(valid) is not bool
                or not 0. <= raw <= 1. or len(measured) != len(roles)):
            raise ValueError('timing checks must follow the registered producer and omission assignments')
        if not valid or raw < floor:
            status = 'mode_mismatch' if not valid else 'ordinary_loss'
        else:
            for index, (role, packets) in enumerate(zip(roles, measured, strict=True)):
                if any(lag not in timing.LAGS or token not in role.tokens or count < 1
                       for (lag, token), count in packets):
                    raise ValueError('a timing measurement must preserve the archived alphabet and checked window')
                if active == index:
                    arrivals[index].append(dict(packets))
                elif packets:
                    status = 'unsupported'
        if status is not None and position+1 != len(resets):
            raise ValueError('a falsifying probe ends the timing check immediately')
    if status is None:
        if len(resets) != len(order):
            raise ValueError('a valid timing check requires both complete folds')
        delays = [timing.supported_delays(role, packets) for role, packets in zip(roles, arrivals, strict=True)]
        codes = tuple((role.cue, role.command, value, role.tokens) for role, value in zip(roles, delays, strict=True))
        status = ('unsupported' if not all(delays) else 'unchanged' if codes == original[2] else 'rebound')
        if status == 'rebound' and attempt['rules'] != (((*original[:2], codes, *original[3:]), empty), *decisions):
            raise ValueError('a timing rebind must retain the archived controller apart from the tested delays')
    if status != fitted['timing_status']:
        raise ValueError('recorded timing status differs from its protected evidence')
    if status in ('mode_mismatch', 'ordinary_loss') and (
            attempt['rules'] is not None or attempt['audit']['status'] != 'mode_mismatch'):
        raise ValueError('an invalid or unsafe timing probe must invalidate the pending release')


def run(world, reference, seed, floor, score, arm, **kwargs):
    with patch.object(live, 'ARCHIVE', timing.Repair if arm == COMPARED else live.ARCHIVE):
        return BASE_RUN(world, reference, seed, floor, score, PREDICTIVE, **kwargs)


def case(identity):
    with patch.object(live, 'run', run):
        result = live.case(identity, verify_attempt=verify_attempt)
    result['arms'] = dict(zip(ARMS, (result['arms'][arm] for arm in live.ARMS), strict=True))
    return result


def matrix(shards):
    return [dict(task=task, law=law, shard=shard)
            for task, law, shard in product(live.PANELS, live.LAWS, range(shards))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_json(args.output, list(pool.map(case, product(live.PANELS, live.LAWS, DRAWS))))
