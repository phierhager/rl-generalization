"""Compare position-history and command-aware capture after a coordinate is masked."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import control_history_chart as chart
from wide_transfer import control_history_chart_development as disclosed
from wide_transfer import event_motion_development as motion
from wide_transfer import event_motion_observer as current
from wide_transfer import event_motion_evidence_budget as validation
from wide_transfer import event_segmented_feedback as events
from wide_transfer import history_reachable_capture as reachable
from wide_transfer import reachable_capture_development as source


def learn(fixture, family, seed, arm):
    process = fixture.Episodes(family, 'observation', 0, f'{seed}:fit')
    try:
        reference, capability = fixture.reference(process), process.pressure_capability()
        allowed = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        trials = motion.discovery.Trials(process, capability, 26_000, process.baseline, lambda _: process.raw)
        with patch.object(process, 'discovery_scope', True):
            scout = motion.cycle.sample(trials, reference, allowed, seed, 24, 'hidden_capture_scout')
            identified = events.identify(scout, allowed, verify_cues=True)
            if identified is None:
                return (), process.spent, False, None, None
            plan, count = identified
            commands = tuple(command for command in allowed if command != plan.latch)
            logs = motion.cycle.sample(trials, reference, commands, seed, 36, 'hidden_capture_chart')
            tester = disclosed.HeldCommand(commands, reference.fallback, 4, f'{seed}:held-command')
            held = motion.cycle.interventions.histories(trials, tester, validation.VALIDATE, 'hidden_capture_bursts')
            def position_policy():
                result = current.fit(plan, count, logs, allowed)
                if result is None or not validation.chart_check(result[0], count, held, allowed, result[1], current.TAG):
                    return (), process.spent, False, None, None
                rules, error = events.goals(trials, reference, result[0], count, result[1], seed,
                                            controller=current.Controller, tag=current.TAG)
                return rules, process.spent, True, result[1][1][1], error

            if arm == 'position_difference':
                return position_policy()
            estimate, ratio = chart.models(plan, logs, commands, previous_action=arm != 'history_only')
            parts = tuple(part for episode in events.segments(held, plan.cues) for part in episode)
            independent = chart.samples(parts, plan, commands, 8)
            if estimate is None or ratio > .10 or len(independent[0]) < 32 or estimate.error(independent) > .10:
                if arm == 'validated_choice':
                    return position_policy()
                return (), process.spent, False, ratio, None
            if arm == 'validated_choice':
                uncorrected, reference_error = chart.models(plan, logs, commands, previous_action=False)
                if (uncorrected is None or ratio > .5 * reference_error
                        or estimate.error(independent) > .5 * uncorrected.error(independent)):
                    return position_policy()
            observed = tuple(part for episode in events.segments(logs, plan.cues) for part in episode)
            rules, error = reachable.fit(trials, reference, plan, count, estimate, commands, observed, seed)
            return rules, process.spent, True, ratio, error
    finally:
        process.close()


def case(identity, *, ablate=False):
    family, draw = identity
    fixture = source.fixture(family)
    seed = f'disclosed-command-aware-capture:{family}:{draw}'
    result = []
    methods = ('position_difference', 'history_only', 'validated_choice') if ablate else ('position_difference', 'command_corrected')
    for arm in methods:
        rules, charge, supported, forecast, credit_error = learn(fixture, family, seed, arm)
        route = rules[0][0][0] if rules else None
        restore = reachable.restore if route == reachable.TAG else current.restore
        audit = motion.admission
        with patch.object(audit, 'restore', restore), patch.object(audit.pressure, 'RESET_REPEATS', 16):
            assessed = audit.admit_and_assess(fixture, family, 'observation', seed, rules, charge)
        result.append(dict(family=family, draw=draw, arm=arm, chart=supported, forecast=forecast, credit=credit_error,
                           fit=charge, proposed=bool(rules), status=assessed['audit']['status'],
                           gain=assessed['offered'], raw_losses=assessed['losses']))
        if ablate:
            result[-1]['route'] = route
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--ablate', action='store_true')
    args = parser.parse_args()
    first = 2100790 if args.ablate else 2100770
    draws = (first - 1,) if args.smoke else range(first, first + 16)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        evaluate = partial(case, ablate=args.ablate)
        write_csv(args.output, [row for batch in pool.map(evaluate, product(disclosed.FAMILIES, draws), chunksize=1)
                               for row in batch])
