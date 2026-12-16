"""Disclosed closed-loop check of earlier protected recertification."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from importlib import import_module
import json
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_timed_guard, feedback_composition_guard, guarded_transfer, local_repeat_guard
from wide_transfer import recourse_substitute_guard, scope_shift_monitor
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.protected_prefix_collection import record_until
from wide_transfer.protected_prefix_evidence import audit_prefix, event_upper
from wide_transfer.protected_prefix_replay import AUDIT_TAIL, COHORTS, LAW_NAMES, read_cases
from wide_transfer.triggered_audit_transfer import MIN_GAIN, PHASES, RISK, first_disagreement_gate


def run_stopped(run, args, world, reference, seed, floor, score):
    repair = False

    def collect(environment, baseline, candidate, trials, limit, audit_seed, enforced_floor, scored_return=None):
        nonlocal repair
        repair = audit_seed.startswith('repair:')
        if not repair:
            return record(environment, baseline, candidate, trials, limit, audit_seed, enforced_floor, scored_return)
        return record_until(environment, baseline, candidate, trials, limit, audit_seed, enforced_floor,
                            AUDIT_TAIL, scored_return)

    def test(samples, floor):
        if not repair:
            return first_disagreement_gate(samples, floor)
        pass_at = audit_prefix(samples, floor, AUDIT_TAIL).joint
        if pass_at is not None and pass_at != samples[-1].finished:
            raise ValueError('the stopped audit did not end at its first valid release')
        approved = pass_at is not None
        return dict(approved=approved, lower_gain=MIN_GAIN if approved else 0.,
                    harm_upper=RISK if approved else 1., conditional_harm_upper=RISK if approved else 1.,
                    displacement_lower=0.)

    def scope_bound(episodes, withdrawals):
        if not repair:
            return original_scope(episodes, withdrawals)
        upper = event_upper(withdrawals, episodes, scope_shift_monitor.CALIBRATION_TAIL)
        return scope_shift_monitor.ScopeAudit(episodes, withdrawals, upper)

    original_scope = scope_shift_monitor.audit_scope
    modules = (guarded_transfer, local_repeat_guard, recourse_substitute_guard, event_timed_guard,
               feedback_composition_guard)
    with ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, 'record', collect))
            stack.enter_context(patch.object(module, 'first_disagreement_gate', test))
        for module in (*modules[1:], scope_shift_monitor):
            stack.enter_context(patch.object(module, 'audit_scope', scope_bound))
        return run(world, reference, seed, floor, score, *args)


def replay(row, cohort):
    name, arm, args = COHORTS[cohort]
    design = import_module(f'wide_transfer.{name}_panel')
    run = import_module(f'wide_transfer.{name}_transfer').run
    family, law, draw = row['family'], row['regime'], row['draw']
    seed = f'{design.NAMESPACE}:{family}:{draw}'
    old = row['arms'][arm]
    world = design.Episodes(family, law, row['switch'], f'training:{seed}')
    try:
        current = run_stopped(run, args, world, design.reference(world), seed, world.baseline,
                              lambda trial: design.raw_return(world, trial))
    finally:
        world.close()
    if (current['initial_time'] != old['initial_time'] or current['alarms'][:1] != old['alarms'][:1]
            or current['paid'] or (current['repair'] is None) != (old['repair'] is None)):
        raise ValueError('the pilot changed the given repair fitting evidence')
    if current['repair'] is not None:
        previous, revised = old['repair'], current['repair']
        through_fit = ('start', 'selection', 'primary', 'screen', 'recourse', 'substitution', 'scheduled',
                       'event_start', 'event_evidence', 'candidate', 'context', 'feedback_start', 'feedback', 'parent')
        if (current['budget']['fit_finished'] != old['budget']['fit_finished']
                or any(json.loads(json.dumps(revised.get(key))) != previous.get(key) for key in through_fit)):
            raise ValueError('the pilot changed the fitting record before policy certification')
    results = []
    for phase, clock in zip(PHASES, row['clocks'], strict=True):
        active = live_at(current['timeline'], clock)
        base, old_score = row['baseline']['value'], old['scores'][phase]
        guarded = design.PANEL.assess_guarded(family, law, seed, active) if active is not None else row['baseline']
        on = active is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < guarded_transfer.OPERATIONAL
        results.append(dict(family=family, regime=law, phase=phase, draw=draw, original_active=old_score['active'],
                            prefix_active=active is not None, original_gain=old_score['offered_value'] - base,
                            prefix_gain=guarded_transfer.OPERATIONAL * (guarded['value'] - base),
                            original_fresh_loss=old_score['offered_harm'], prefix_fresh_loss=on and guarded['harm'],
                            original_cumulative_loss=any(end <= clock for end in old['live_losses']),
                            prefix_cumulative_loss=any(end <= clock for end in current['live_losses'])))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=24)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cohort', choices=COHORTS, required=True)
    args = parser.parse_args()
    design = import_module(f'wide_transfer.{COHORTS[args.cohort][0]}_panel')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        replay_case = partial(replay, cohort=args.cohort)
        rows = [row for pair in pool.map(replay_case, read_cases(design, args.source, args.count), chunksize=2)
                for row in pair]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'rows.csv', rows)
    cells = []
    for family in design.FAMILIES:
        for law in LAW_NAMES:
            for phase in PHASES:
                group = [row for row in rows if (row['family'], row['regime'], row['phase']) == (family, law, phase)]
                if not group:
                    continue
                totals = {name: sum(row[name] for row in group) for name in ('original_active', 'prefix_active',
                          'original_fresh_loss', 'prefix_fresh_loss', 'original_cumulative_loss', 'prefix_cumulative_loss')}
                cells.append(dict(family=family, regime=law, phase=phase, **totals, draws=len(group),
                                  original_gain=mean(row['original_gain'] for row in group),
                                  prefix_gain=mean(row['prefix_gain'] for row in group)))
    write_csv(args.output / 'cells.csv', cells)
