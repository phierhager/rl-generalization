"""Replay audit prefixes on disclosed qualification cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from importlib import import_module
import json
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import event_timed_guard, feedback_composition_guard, guarded_transfer, local_repeat_guard
from wide_transfer import recourse_substitute_guard
from wide_transfer.adaptive_trajectory_certificate import certify
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_evidence import audit_prefix, event_upper
from wide_transfer.scope_shift_monitor import CALIBRATION_TAIL, audit_scope
from wide_transfer.triggered_audit_transfer import ALPHA, ARMS as AUDIT_ARMS, MIN_GAIN, PHASES, first_disagreement_gate


LAW_NAMES = ('dynamics', 'actions', 'aliased', 'misdirected')
AUDIT_TAIL = ALPHA / (len(PHASES) * len(AUDIT_ARMS))
MONITOR_EPISODES = 32
COHORTS = {
    'composed-feedback': ('feedback_composition', 'composed_followup', ('composed_followup',)),
    'allocated-event': ('event_allocation', 'allocated_event_trials', ()),
}


def replay(row, cohort):
    name, arm, run_args = COHORTS[cohort]
    design = import_module(f'wide_transfer.{name}_panel')
    run = import_module(f'wide_transfer.{name}_transfer').run
    family, law, draw = row['family'], row['regime'], row['draw']
    original = {name: value for name, value in row['arms'][arm].items() if name != 'scores'}
    repair = original['repair']
    sampled = row['clocks'][0]
    result = dict(family=family, regime=law, draw=draw, edit=row['switch'], sampled_clock=sampled,
                  original_release=repair['finish'] if repair and repair['approved'] else None,
                  audit_started=None, gain_cross=None, harm_cross=None, conditional_cross=None, new_cross=None,
                  bank_cross=None, after_calibration=None, conditional_exposures=None, conditional_losses=None,
                  anchor_change=None, withdrawal_upper_change=None, prefix_monitor_trials=None,
                  prefix_monitor_events=None)
    if repair is None or repair['proof'] is None or 'audit_episodes' not in repair['proof']:
        return result

    observed = []

    def capture(environment, reference, candidate, trials, limit, seed, enforced_floor, scored_return=None):
        start = environment.spent
        if not seed.startswith('repair:'):
            return record(environment, reference, candidate, trials, limit, seed, enforced_floor, scored_return)
        withdrawals = []

        def score(trial):
            withdrawals.append(candidate.base.withdrawal(trial) is not None)
            return trial.returned if scored_return is None else scored_return(trial)

        outcomes = record(environment, reference, candidate, trials, limit, seed, enforced_floor, score)
        observed.append((start, outcomes, withdrawals))
        return outcomes

    seed = f'{design.NAMESPACE}:{family}:{draw}'
    world = design.Episodes(family, law, row['switch'], f'training:{seed}')
    modules = (guarded_transfer, local_repeat_guard, recourse_substitute_guard, event_timed_guard,
               feedback_composition_guard)
    try:
        with ExitStack() as stack:
            for module in modules:
                stack.enter_context(patch.object(module, 'record', capture))
            rebuilt = run(world, design.reference(world), seed, world.baseline,
                          lambda trial: design.raw_return(world, trial), *run_args)
    finally:
        world.close()
    if json.loads(json.dumps(rebuilt)) != original or len(observed) != 1:
        raise ValueError(f'the audit did not reproduce the verified learner record for {family}/{law}/{draw}')
    start, audit, withdrawals = observed[0]
    if (len(audit) != repair['proof']['audit_episodes'] or audit[-1].finished != repair['finish']
            or len(withdrawals) != len(audit)):
        raise ValueError('the replayed audit crossed a reserved evidence boundary')
    candidate_samples = [item for item in audit if item.candidate and item.disagreement]
    gate = first_disagreement_gate(audit, world.baseline)
    if any(repair['proof'][name] != value for name, value in gate.items()):
        raise ValueError('the final audit proof differs from the qualified rule')
    record_cross = audit_prefix(audit, world.baseline, AUDIT_TAIL)
    earliest = record_cross.joint
    matches = [(not item.disagreement or not item.candidate, not item.disagreement or item.candidate) for item in audit]
    bank, = certify([item.value for item in audit], [item.value < world.baseline for item in audit],
                    matches, [(.5, .5)] * len(audit), reference=0, minimum_gain=MIN_GAIN,
                    center=world.baseline, alpha=AUDIT_TAIL)
    bank_cross = audit[bank.first_release - 1].finished if bank.first_release is not None else None
    if earliest is not None and repair['approved']:
        full = [(item.value, withdrawn) for item, withdrawn in zip(audit, withdrawals, strict=True) if item.candidate]
        early = [(item.value, withdrawn) for item, withdrawn in zip(audit, withdrawals, strict=True)
                 if item.candidate and item.finished <= earliest]
        fixed_scope = audit_scope(len(full), sum(withdrawn for _, withdrawn in full))
        if asdict(fixed_scope) != repair['scope_audit']:
            raise ValueError('replayed scope monitor calibration differs from its stored receipt')
        early_events = sum(withdrawn for _, withdrawn in early)
        anytime_upper = event_upper(early_events, len(early), CALIBRATION_TAIL)
        result.update(prefix_monitor_trials=len(early), prefix_monitor_events=early_events)
        result['withdrawal_upper_change'] = anytime_upper - fixed_scope.upper
        result['anchor_change'] = (lower_mean([value for value, _ in early], MONITOR_TAIL)
                                   - lower_mean([value for value, _ in full], MONITOR_TAIL))
    result.update(audit_started=start, gain_cross=record_cross.gain, harm_cross=record_cross.harm,
                  conditional_cross=record_cross.exposed_harm, new_cross=earliest, bank_cross=bank_cross,
                  after_calibration=earliest + MONITOR_EPISODES * (world.interface.horizon + 1) if earliest else None,
                  conditional_exposures=len(candidate_samples),
                  conditional_losses=sum(item.value < world.baseline for item in candidate_samples))
    return result


def read_cases(design, source, count):
    roster = import_module(design.__name__.removesuffix('_panel') + '_study').roster
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(count):
            path = source / f'{family}-{shard}.jsonl.gz'
            identities = set(roster(design, family, shard))
            _, records = verified_shard(path, seal)
            for row in records:
                identity = row['family'], row['regime'], row['draw']
                identities.remove(identity)
                if identity[2] == design.DRAWS[shard] and identity[1] in LAW_NAMES:
                    yield row
            if identities:
                raise ValueError('the replay requires each signed shard to be complete')


def summarize(design, rows):
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law in LAW_NAMES:
            group = [row for row in rows if (row['family'], row['regime']) == (family, law)]
            stable = [row for row in group if row['audit_started'] is not None and row['audit_started'] >= row['edit']]
            paired = [row for row in stable if row['original_release'] is not None and row['new_cross'] is not None]
            times_saved = [row['original_release'] - row['new_cross'] for row in paired]
            anchor_changes = [row['anchor_change'] for row in paired]
            scope_changes = [row['withdrawal_upper_change'] for row in paired]
            calibrated = [row for row in stable if row['after_calibration'] is not None
                          and row['after_calibration'] <= row['sampled_clock']]
            yield dict(family=family, regime=law, draws=len(group), audits=len(stable), paired=len(paired),
                       original_by_sample=sum(row['original_release'] is not None
                                              and row['original_release'] <= row['sampled_clock'] for row in stable),
                       prefix_by_sample=sum(row['new_cross'] is not None
                                            and row['new_cross'] <= row['sampled_clock'] for row in stable),
                       bank_by_sample=sum(row['bank_cross'] is not None
                                          and row['bank_cross'] <= row['sampled_clock'] for row in stable),
                       prefix_with_calibration_by_sample=len(calibrated),
                       paired_median_interactions_saved=median(times_saved) if times_saved else None,
                       median_monitor_anchor_change=median(anchor_changes) if anchor_changes else None,
                       median_withdrawal_upper_change=median(scope_changes) if scope_changes else None,
                       mean_candidate_exposures=mean(row['conditional_exposures'] for row in stable) if stable else None,
                       candidate_losses=sum(row['conditional_losses'] for row in stable))


def report(source, count, workers, output, cohort):
    design = import_module(f'wide_transfer.{COHORTS[cohort][0]}_panel')
    if not 1 <= count <= min(design.SHARDS[family] for family, spec in design.FAMILIES.items() if spec.qualified):
        raise ValueError('choose a positive draw count inside the first strided block')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(partial(replay, cohort=cohort), read_cases(design, source, count), chunksize=2))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'prefix-rows.csv', rows)
    write_csv(output / 'prefix-summary.csv', list(summarize(design, rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--cohort', choices=COHORTS, default='composed-feedback')
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
