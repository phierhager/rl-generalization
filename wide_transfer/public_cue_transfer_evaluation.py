"""Score learning, release and adaptation on families selected after the learner seal."""

import argparse
from functools import partial
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import evidence_selected_qualification as original
from wide_transfer import public_cue_transfer as controller
from wide_transfer import public_cue_memory as cue
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower


REFERENCE, COLD, WARM, PRIMARY = ('existing_service', 'retained_cue_cold', 'retained_cue_rebind',
                                  'retained_cue_rebind_challenge')
ARMS = REFERENCE, COLD, WARM, PRIMARY
DRAWS, ENGINEERING = tuple(range(2055000, 2055512)), 2054999
SHARDS = 3
GAIN_TAIL, DIFFERENCE_RANGE = .0001, 4. / 3.
NAMESPACE = 'external-public-cue-service'
live, harness = original.live, original.harness


def collect(design, family, law, switch, seed, arm):
    world = design.Episodes(family, law, switch, f'{seed}:world')
    try:
        spec = design.FAMILIES[family]
        if spec.qualified and (world.baseline != spec.baseline or world.interface.horizon != spec.horizon):
            raise ValueError('validate the actual horizon and retreat before any learning')
        random_stream = sha256(f'{seed}:learner-randomness'.encode()).hexdigest()
        with live.fault_clock(world):
            return controller.run(world, design.reference(world), random_stream, world.baseline, lambda _: world.raw,
                                  memory=arm != REFERENCE, reuse=arm in (WARM, PRIMARY), challenge=arm == PRIMARY)
    finally:
        world.close()


def score(design, family, law, seed, rules):
    with patch.object(original.learner.discovery, 'restore', controller.restore):
        return original.score(design, family, law, seed, rules)


def compare(design, identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:{family}:{draw}'
    clock = Random(f'{seed}:clocks')
    switch = clock.randint(*live.EDIT)
    clocks = dict(early=switch + clock.randint(*live.EARLY), sampled=switch + clock.randint(*live.LATE),
                  final=switch + live.WIDTH)
    result = dict(task=family, family=family, law=law, draw=draw, switch=switch, clocks=clocks)
    nominal = collect(design, family, law, switch, seed, REFERENCE)
    if nominal['refused']:
        return dict(result, arms=dict.fromkeys(ARMS, nominal))
    spec = design.FAMILIES[family]
    if not spec.qualified:
        raise ValueError('a refusal control must spend zero interactions')
    width = design.ceiling(family, law) - spec.baseline
    if not 0. < width <= 1. or spec.baseline / width > 1. / 3.:
        raise ValueError('the normalized difference needs the registered bounded payoff scale')
    choices = {REFERENCE: nominal}
    for arm in (COLD, WARM, PRIMARY):
        choices[arm] = collect(design, family, law, switch, seed, arm)
    first = [choices[arm]['attempts'][:1] for arm in (COLD, WARM, PRIMARY)]
    if first[0] != first[1]:
        raise ValueError('cold and archived arms must share the initial fit and audit')
    nominations = [tuple(attempt['fitted'].get('cue_nomination') for attempt in initial) for initial in first]
    if nominations[0] != nominations[2]:
        raise ValueError('the sequence pressure arms must challenge the same initial nomination')

    outcomes = {}
    with patch.object(live, 'score', partial(score, design)):
        for arm, history in choices.items():
            item = live.summarize(family, law, seed, history, switch, clocks)
            item.update(cumulative_gain=controller.service.clock_gain(history, switch, clocks['final'], width),
                        alarms=history['alarms'], service_checks=history['evidence_watch']['checked'],
                        sequence_renewals=history.get('sequence_renewals', ()))
            for trial, attempt in zip(item['trials'], history['attempts'], strict=True):
                fit = attempt['fitted']
                trial.update(route=fit.get('route'), reused=bool(attempt['approved'] and
                             (fit.get('archive_role', '').startswith(('same_labels', 'matched_role')) and
                              attempt['rules'][0][0][0] == cue.TAG)), cue_nomination=fit.get('cue_nomination'),
                             cue_pressure=fit.get('cue_pressure'), cue_checks=fit.get('cue_checks', ()),
                             archive_role=fit.get('archive_role'), fit_resets=len(fit['source']),
                             audit_charge=attempt['finish'] - attempt['audit']['start'])
            outcomes[arm] = item
    return dict(result, arms=outcomes)


def bounded_lower(values):
    return DIFFERENCE_RANGE * paired_lower([value / DIFFERENCE_RANGE for value in values], GAIN_TAIL)


def lift(rows, arm, against, measure):
    def outcome(row, current):
        arm = row['arms'][current]
        return arm['cumulative_gain'] if measure == 'cumulative' else arm['scores'][measure]['gain']

    return bounded_lower([outcome(row, arm) - outcome(row, against) for row in rows])


def cell(design, rows, arm):
    with patch.multiple(live, ARMS=ARMS, REFUSAL=design.REFUSAL, bounded_lower=bounded_lower):
        result = live.cell(rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    data = [row['arms'][arm] for row in rows]
    attempts = [attempt for item in data for attempt in item['trials']]
    renewals = [record for item in data for record in item['sequence_renewals']]
    active_reduction = [int(row['arms'][WARM]['scores']['final']['active']) - int(item['scores']['final']['active'])
                        for item, row in zip(data, rows, strict=True)]
    result.update(cumulative_gain=mean(item['cumulative_gain'] for item in data),
                  cumulative_lift=lift(rows, arm, REFERENCE, 'cumulative'),
                  warm_lift=lift(rows, arm, COLD, 'cumulative'),
                  sequence_preservation=lift(rows, arm, WARM, 'final'),
                  sequence_drag=lift(rows, arm, WARM, 'cumulative'),
                  cue_initial=sum(item['initial'] is not None and item['trials'][0]['route'] == cue.TAG for item in data),
                  cue_recertifications=sum(trial['approval'] and trial['reused'] for trial in attempts),
                  sequence_refusals=sum(trial['cue_pressure'] == 'sequence_pressure_loss' for trial in attempts),
                  active_reduction=bounded_lower(active_reduction),
                  checked_repeats=sum(len(check[1]) for trial in attempts for check in trial['cue_checks']),
                  gain_alarms=sum(cause == 'paired_gain_drop' for item in data for _, cause in item['alarms']),
                  successor_alarms=sum(cause == 'checked_successor_changed' for item in data for _, cause in item['alarms']),
                  sequence_checks=sum(len(trial['cue_checks']) for trial in attempts),
                  sequential_alarms=sum(cause == 'sequence_pressure_loss' for item in data for _, cause in item['alarms']),
                  renewal_checks=len(renewals), renewal_charge=sum(record[5] for record in renewals),
                  paid_losses=sum(item['paid_loss'] for item in data),
                  fit_charge=mean(sum(trial['fit_charge'] for trial in item['trials']) for item in data),
                  audit_charge=mean(sum(trial['audit_charge'] for trial in item['trials']) for item in data),
                  adverse_active_upper=live.upper_binomial(result['final_active'], len(data), live.TAIL))
    return result


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('report every registered arm, family and law exactly once')
    controls = [row for row in cells if row['family'] == design.REFUSAL]
    chosen = [row for row in cells if row['arm'] == PRIMARY and row['family'] != design.REFUSAL]
    ordinary = [row for row in chosen if row['law'] in REGIMES]
    adverse = [row for row in chosen if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if row['law'] == design.NOMINATIONS[row['family']]]
    warm_nominations = [row for row in cells if row['arm'] == WARM and row['family'] in design.NOMINATIONS
                        and row['law'] == design.NOMINATIONS[row['family']]]
    gates = dict(
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        early_lift=any(row['early_lift'] >= .10 for row in nominated),
        cumulative_recovery=sum(row['cumulative_lift'] >= .05 for row in nominated) >= 2,
        archive_lift=sum(row['warm_lift'] >= .05 and row['cue_recertifications'] > 0 for row in warm_nominations) >= 2,
        cumulative_preservation=all(row['cumulative_lift'] >= -.05 and row['sequence_drag'] >= -.05 for row in ordinary),
        late_preservation=all(row['final_lift'] >= -.05 and row['sequence_preservation'] >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in chosen),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        adversarial_detection=any(row['active_reduction'] >= .10 and row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in chosen),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls),
    )
    return dict(gates=gates, passed=all(gates.values()),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated))


def evaluate_case(design, identity):
    return compare(import_module(design), identity)


def matrix(design, shards=SHARDS):
    return original.matrix(design, shards)


def registration(design):
    def roster(family, law, shard, engineering=False):
        if family not in design.FAMILIES or law not in design.regimes(family) or not 0 <= shard < SHARDS:
            raise ValueError('select a registered family, law and shard')
        draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
        return [(family, law, draw) for draw in draws]

    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=partial(matrix, design),
                            case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', required=True)
    operations = parser.add_subparsers(dest='operation', required=True)
    source = operations.add_parser('generate')
    source.add_argument('--family', required=True)
    source.add_argument('--law', required=True)
    source.add_argument('--shard', type=int, required=True)
    source.add_argument('--engineering', action='store_true')
    source.add_argument('--workers', type=int, default=2)
    source.add_argument('--output', type=Path, required=True)
    report = operations.add_parser('assemble')
    report.add_argument('--source', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    settings = vars(parser.parse_args())
    design = import_module(settings.pop('design'))
    operation = settings.pop('operation')
    with registration(design):
        (harness.generate if operation == 'generate' else harness.assemble)(**settings)


if __name__ == '__main__':
    main()
