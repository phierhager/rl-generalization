"""Test a program route after the established return-map route declines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_program_return_screen as policy
from wide_transfer import program_return_screen_study as prior


BASE, BEFORE, AFTER = 'prior_service', 'program_before_map', 'program_after_map'
ARMS = BASE, BEFORE, AFTER
NAMESPACE = 'disclosed-map-priority-before-program-discovery'
ROSTER = {
    prior.STACK: ('stationary', 'dynamics', 'objective', 'observation', 'actions', 'aliased', 'misdirected'),
    prior.CONVERTER: ('dynamics',),
    prior.CLIFF: ('objective',),
    prior.AUTOFOCUS: ('dynamics',),
    prior.MELODY: ('stationary', 'observation', 'actions', 'aliased', 'misdirected'),
    prior.CHANNEL: ('observation',),
    prior.GROUP: ('objective',),
}


def map_first(trials, reference, capability, seed, *, placebo, counts, arm, counters, screening, program_counts):
    existing = policy.BASE_MAP(trials, reference, capability, seed, placebo=placebo, counts=counts, arm=arm,
                               counters=counters)
    if existing or not trials.clean:
        return existing
    baseline = getattr(trials, 'program_reference', None)
    return policy.nominate(trials, reference, capability.allowed_commands, seed, baseline, screening, program_counts)


def evaluate(design, identity, arm, namespace=NAMESPACE):
    finder = map_first if arm == AFTER else policy.discover
    with patch.object(policy, 'discover', finder):
        return policy.evaluate(design, identity, policy.BASE if arm == BASE else policy.RANK, namespace)


def compare(identity):
    family, law, draw = identity
    rows = []
    for arm in ARMS:
        result = evaluate(prior.PANELS[family], identity, arm)
        trace, = result['arms'].values()
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **trace['program_return_screen'],
                         early_gain=trace['scores']['early']['gain'], final_gain=trace['scores']['final']['gain'],
                         cumulative_gain=trace['cumulative_gain'], final_active=trace['scores']['final']['active'],
                         program_admissions=sum(t['approval'] and t['route']==policy.TAG for t in trace['trials']),
                         raw_loss=trace['any_raw_loss'], paid_loss=trace['paid_loss'], scope_failure=trace['scope_failure']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=16)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = ((family, law, draw) for family, laws in ROSTER.items()
             for law, draw in product(laws, range(args.first_draw, args.first_draw+args.draws)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
