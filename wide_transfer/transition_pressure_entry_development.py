"""Move the existing command-pair pressure check before transition-policy release."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import joint_reply_transfer_external as disclosed
from wide_transfer import observed_dynamics_service as pressure
from wide_transfer import reply_pattern_live_development as previous


REFERENCE, MATCHED, PRIMARY = ARMS = ('current_transition_admission', 'ordinary_check_before_transition_admission',
                                      'pressure_before_transition_admission')
TAG = 'checked_terminal_transition_plan'
BASE_FIT = previous.prior.FIT
NAMESPACE = 'disclosed-pressure-before-transition-entry'


def fit(learner, world, reference, capability, deadline, seed, floor, score, *, counts, arm):
    catalogue = capability.catalogue
    checks = (len(catalogue.names)-1) * pressure.REPAIR_CHALLENGES
    reserve = checks * (world.interface.horizon+1)
    cutoff = max(world.spent, deadline-reserve)
    choices, status, details = BASE_FIT(learner, world, reference, capability, cutoff, seed, floor, score)
    if not choices or choices[0][2][0][0][0] != TAG:
        return choices, status, details
    counts['nominations'] += 1
    before = world.spent
    original_probe = pressure.cue.sequence_probe

    def ordinary(trials, actor, _mode, commands):
        return original_probe(trials, actor, catalogue.ordinary, commands)

    if arm == MATCHED:
        with patch.object(pressure.cue, 'sequence_probe', ordinary):
            reason = pressure.repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
    else:
        reason = pressure.repair_challenge(world, reference, capability, deadline, seed, floor, score, details)
    counts['charge'] += world.spent - before
    if reason is None:
        counts['checked'] += 1
        return choices, status, details
    counts[reason] += 1
    details['route'] = reason
    if reason == 'command_pair_pressure_loss':
        learner.renewal.fault_seen = True
    return (), 'mode_mismatch' if reason == 'mode_mismatch' else 'complete', details


def run(identity, arm):
    counts = dict(nominations=0, checked=0, charge=0, command_pair_pressure_loss=0, mode_mismatch=0,
                  repair_challenge_unresolved=0)
    builder = BASE_FIT if arm == REFERENCE else partial(fit, counts=counts, arm=arm)
    with patch.object(previous.prior, 'FIT', builder), patch.object(previous.patterns, 'FIT', 48):
        entry = previous.run_case(disclosed, identity, previous.ARMS[1], NAMESPACE)
    trace, = entry.pop('arms').values()
    return entry, trace, counts


def compare(case):
    family, law, draw = case
    records = []
    shared = None
    for arm in ARMS:
        header, trace, counts = run(case, arm)
        if shared is not None and header != shared:
            raise ValueError('compare the admission interventions on the same world and clocks')
        shared = header
        checked = [r for r in trace['trials'] if r['approval'] and r['finish'] <= header['clocks']['final']]
        records.append(dict(family=family, law=law, draw=draw, arm=arm, **counts,
                            early_gain=trace['scores']['early']['gain'], final_gain=trace['scores']['final']['gain'],
                            final_active=trace['scores']['final']['active'], cumulative_gain=trace['cumulative_gain'],
                            approvals=len(checked), approvals_after_edit=sum(r['finish']>=header['switch'] for r in checked),
                            losses=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure']))
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=32)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    family = disclosed.tasks.REPORTS
    cases = product((family,), disclosed.regimes(family), range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
