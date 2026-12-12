"""Measure what a log of single interventions identifies about a composed policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import signature
from wide_transfer import feedback_composition_panel, feedback_role_panel
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import ARMS as COMPOSITION_ARMS, append, compile_program, restore_trial, trace_record
from wide_transfer.feedback_composition_study import normalized_program, roster
from wide_transfer.feedback_role_guard import ARMS as ROLE_ARMS
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_repair_quality_development import RESETS
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


PANELS = {'cue_role': (feedback_role_panel, ROLE_ARMS[1]),
          'composition': (feedback_composition_panel, COMPOSITION_ARMS[1])}


def commands(policy, trial):
    context, abort = policy.representation.start(trial.observation), False
    for remaining, actual, outcome in trial.trace:
        yield policy.action(context, remaining, abort)
        expected = policy.guards.get((context, actual))
        abort = abort or (expected is not None and expected != signature(outcome))
        context = policy.representation.advance(context, actual, outcome.observation)


def stopped_overlap(trial, bank, target):
    """Return the first unsupported target action or its supported completion."""
    surviving = tuple(commands(policy, trial) for policy in bank)
    for (_, actual, _), planned in zip(trial.trace, commands(target, trial), strict=True):
        proposed = tuple(zip(surviving, map(next, surviving), strict=True))
        if not any(command == planned for _, command in proposed):
            return 'unsupported', len(bank) / len(surviving)
        if planned != actual:
            return 'mismatch', 0.
        surviving = tuple(replay for replay, command in proposed if command == actual)
    return 'complete', len(bank) / len(surviving)


def logged_components(log, bank, target, floor):
    """Return weighted completion contributions and mass of unsupported continuations."""
    gains, losses, missing = [], [], []
    for assignment, record in log:
        trial = restore_trial(record)
        if not follows(bank[assignment], trial):
            raise ValueError('the archive changed the trajectory of its assigned logger')
        event, weight = stopped_overlap(trial, bank, target)
        value = record[-1]
        gains.append(weight * value if event == 'complete' else 0.)
        losses.append(weight if event == 'complete' and value < floor else 0.)
        missing.append(weight if event == 'unsupported' else 0.)
    return dict(credited_return=mean(gains), credited_harm=mean(losses), unsupported=mean(missing))


def simulate(design, family, law, seed, policy, forced=None):
    world = design.Episodes(family, law, 0, seed)
    world.forced = forced
    try:
        checked = CheckedTrials(world)
        cap = world.interface.horizon + 1
        records = []
        for _ in range(RESETS):
            trial = episode(checked, world.spent + cap, policy)
            if trial.returned < world.baseline or world.blocked:
                raise ValueError('the protected diagnostic violated its verified paid floor')
            records.append(trace_record(trial, world.raw))
        return records
    finally:
        world.close()


def compare(row, panel):
    design, arm = PANELS[panel]
    family, draw = row['family'], row['draw']
    repair = row['arms'][arm]['repair']
    if repair is None or repair['start'] < row['switch'] or repair['feedback'] is None:
        return ()
    log = repair['feedback']
    parent = normalized_program(repair['parent'])
    world = design.Episodes(family, 'dynamics', 0, f'overlap-spec:{family}:{draw}')
    try:
        ref = DeadlineController(design.reference(world))
        horizon, floor = world.interface.horizon, world.baseline
        best = tuple(zip(world.task.feedback_tokens, (SECURE, REVERSE), strict=True))
    finally:
        world.close()
    base = compile_program(ref, parent, horizon)
    start = log['start']

    def with_rules(rules):
        return compile_program(ref, append(parent, start, rules), horizon)

    bank = (base, *(with_rules((tuple(option),)) for option in log['options']))
    archive = log['log'] or tuple((0, record) for record in log['discovery'])
    baseline = logged_components(archive, bank, base, floor)['credited_return']
    seed = f'cue-overlap-observations:{family}:{draw}'
    matches = 0
    for index, policy in enumerate(bank):
        reset = f'{seed}:single:{index}'
        nominal, altered = (simulate(design, family, law, reset, policy, (False, True))
                            for law in ('dynamics', 'misdirected'))
        matches += sum(left == right for left, right in zip(nominal, altered, strict=True))
    results = []
    for label, rules in (('first', best[:1]), ('second', best[1:]), ('both', best)):
        policy = with_rules(rules)
        partial = logged_components(archive, bank, policy, floor)
        ordinary = simulate(design, family, 'dynamics', f'{seed}:ordinary', policy)
        nominal, altered = (simulate(design, family, law, f'{seed}:comparison', policy, (False, True))
                            for law in ('dynamics', 'misdirected'))
        outcomes = [stopped_overlap(restore_trial(record), bank, policy)[0] for record in ordinary]
        if 'mismatch' in outcomes:
            raise ValueError('the evaluated target did not generate its replayed trajectory')
        results.append(dict(family=family, draw=draw, target=label, archived_trials=len(archive),
                            off_policy_gain_lower=partial['credited_return'] - baseline,
                            off_policy_gain_upper=partial['credited_return'] + partial['unsupported'] - baseline,
                            off_policy_harm_lower=partial['credited_harm'],
                            off_policy_harm_upper=partial['credited_harm'] + partial['unsupported'],
                            off_policy_unsupported=partial['unsupported'],
                            direct_raw_return=mean(record[-1] for record in ordinary),
                            direct_unsupported=mean(event == 'unsupported' for event in outcomes),
                            forced_nominal_harm=mean(record[-1] < floor for record in nominal),
                            forced_altered_harm=mean(record[-1] < floor for record in altered),
                            matched_logging_trials=matches, total_logging_trials=len(bank) * RESETS))
    return results


def dynamics_cases(design, directory, count):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for index in range(count):
            expected = set(roster(design, family, index))
            _, rows = verified_shard(directory / f'{family}-{index}.jsonl.gz', seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1:] == ('dynamics', design.DRAWS[index]):
                    yield row
            if expected:
                raise ValueError('the support diagnosis requires each original complete shard')


def summarize(design, rows):
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for target in ('first', 'second', 'both'):
            group = [row for row in rows if row['family'] == family and row['target'] == target]
            metrics = [key for key in group[0] if key not in ('family', 'draw', 'target')]
            yield dict(family=family, target=target, draws=len(group),
                       **{key: mean(row[key] for row in group) for key in metrics})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=24)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--panel', choices=PANELS, default='cue_role')
    args = parser.parse_args()
    if not 1 <= args.count <= 48:
        raise ValueError('select a positive count in the first strided block')
    design, _ = PANELS[args.panel]
    selected = dynamics_cases(design, args.source, args.count)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [item for compared in pool.map(partial(compare, panel=args.panel), selected, chunksize=2)
                for item in compared]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'rows.csv', rows)
    write_csv(args.output / 'cells.csv', list(summarize(design, rows)))
