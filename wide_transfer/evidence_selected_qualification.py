"""Score the frozen evidence-selected learner on later-registered environment families."""

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import evidence_selected_service as learner
from wide_transfer import live_terminal_repair_study as live
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.study import upper_binomial


NAMESPACE = 'external-evidence-selected-service'
BASELINE, REPAIR = 'existing_watch_and_cold_fit', 'evidence_checks_and_refitting'
ARMS = BASELINE, REPAIR
NOMINATED_LAWS = 'objective', 'dynamics', 'observation', 'actions'
DRAWS, ENGINEERING = tuple(range(2050500, 2051012)), 2050499
SHARDS, TAIL = 3, .00005
USE_CENSORED_PAYOFF = True
WITNESS_RESETS, WITNESS_GAIN = 128, .95
harness = live.harness


def headroom(design):
    evidence = []
    for family, spec in sorted(design.FAMILIES.items()):
        if not spec.qualified:
            continue
        for law in REGIMES:
            world = design.Episodes(family, law, 0, f'{NAMESPACE}:independent-witness:{family}:{law}')
            try:
                capability = world.pressure_capability()
                if capability is None or world.baseline != spec.baseline:
                    raise ValueError('the registered reference requires protected ordinary assessment')
                controller = learner.discovery.base.DeadlineController
                reference = controller(design.reference(world))
                witness = controller(design.witness(world, law))
                checked = live.CheckedTrials(live.EvidenceEpisodes(world, world.read_before_action))
                floor, ordinary = world.baseline, capability.catalogue.ordinary
                values = []
                for _ in range(WITNESS_RESETS):
                    for actor in (reference, witness):
                        _, payout, _, verified = live.authenticated_reset(world, checked, actor, ordinary,
                                                                           floor, lambda _: world.raw)
                        if not verified or payout < floor or actor is reference and payout != floor:
                            raise ValueError(f'{family} {law} violated the independent witness or reference check')
                        if actor is witness:
                            values.append(payout)
                ceiling = design.ceiling(family, law)
                if not floor < ceiling <= 1:
                    raise ValueError('provide an independently justified improvement bound')
                gain = (mean(values) - floor) / (ceiling - floor)
                if gain < WITNESS_GAIN:
                    raise ValueError(f'{family} {law} has insufficient demonstrated oracle headroom')
                evidence.append(dict(family=family, law=law, resets=WITNESS_RESETS, reference=floor,
                                     oracle=ceiling, witness=mean(values), relative_gain=gain, charged=world.spent))
            finally:
                world.close()
    return evidence


def collect(design, family, law, switch, seed, repair):
    world = design.Episodes(family, law, switch, seed)
    try:
        specification = design.FAMILIES[family]
        if specification.qualified and (world.baseline != specification.baseline
                                        or world.interface.horizon != specification.horizon):
            raise ValueError('registered retreat payout and horizon must agree with the live interface')
        reference = design.reference(world)
        learner_seed = sha256(f'{seed}:learner-randomness'.encode()).hexdigest()
        with live.fault_clock(world):
            return learner.run(world, reference, learner_seed, world.baseline, lambda _: world.raw,
                               repair=repair, use_censored=USE_CENSORED_PAYOFF)
    finally:
        world.close()


def score(design, family, law, seed, rules):
    if not rules:
        return dict(gain=0., raw_loss=False, valid=True)
    world = design.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        capability, floor = world.pressure_capability(), world.baseline
        actor = learner.discovery.restore(design.reference(world), world.interface.horizon, rules, evidence=True)
        checked = live.CheckedTrials(live.EvidenceEpisodes(world, world.read_before_action))
        returns = [live.authenticated_reset(world, checked, actor, capability.catalogue.ordinary, floor, lambda _: world.raw)
                   for _ in range(live.ASSESSMENTS)]
        values = [value for _, value, _, _ in returns]
        return dict(gain=(mean(values) - floor) / (design.ceiling(family, law) - floor),
                    raw_loss=min(values) < floor, valid=all(verified for _, _, _, verified in returns))
    finally:
        world.close()


def compare(design, identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:{family}:{draw}'
    clock = Random(f'{seed}:clocks')
    switch = clock.randint(*live.EDIT)
    clocks = dict(early=switch + clock.randint(*live.EARLY), sampled=switch + clock.randint(*live.LATE),
                  final=switch + live.WIDTH)
    header = dict(task=family, family=family, law=law, draw=draw, switch=switch, clocks=clocks)
    base = collect(design, family, law, switch, seed, False)
    if base['refused']:
        return dict(header, arms=dict.fromkeys(ARMS, base))
    if not design.FAMILIES[family].qualified:
        raise ValueError('an unprotected control must decline before its first reset')
    repaired = collect(design, family, law, switch, seed, True)
    if base['attempts'][:1] != repaired['attempts'][:1]:
        raise ValueError('both learners must share their initial fitting and admission')
    floor, ceiling = design.FAMILIES[family].baseline, design.ceiling(family, law)
    if not 0 <= floor < ceiling <= 1:
        raise ValueError('the registered oracle bound must improve on the validated reference payout')
    width = ceiling - floor
    outcomes = {}
    for arm, receipt in zip(ARMS, (base, repaired), strict=True):
        with patch.object(live, 'score', partial(score, design)):
            outcome = live.summarize(family, law, seed, receipt, switch, clocks)
        outcome.update(cumulative_gain=learner.clock_gain(receipt, switch, clocks['final'], width),
                       checked=receipt['evidence_watch']['checked'],
                       alarms=tuple(receipt['alarms']))
        for trial, attempt in zip(outcome['trials'], receipt['attempts'], strict=True):
            fit = attempt['fitted']
            trial['route'] = attempt['rules'][0][0][0] if attempt['rules'] else fit.get('route')
            trial['archive'] = fit.get('archive')
            trial['report_reuse'] = fit.get('details', {}).get('reused', False)
            trial['reused'] = (trial['archive'] or {}).get('used', False) or trial['report_reuse']
            trial['fit_resets'] = len(fit['source'])
            trial['audit_charge'] = attempt['finish'] - attempt['audit']['start']
        outcomes[arm] = outcome
    return dict(header, arms=outcomes)


def cell(design, rows, arm):
    with patch.multiple(live, ARMS=ARMS, REFUSAL=design.REFUSAL):
        values = live.cell(rows, arm)
    if values['family'] == design.REFUSAL:
        return values
    results = [row['arms'][arm] for row in rows]
    attempts = [trial for result in results for trial in result['trials']]
    initial = [result['trials'][0] for result in results if result['trials']]
    routes = Counter(trial['route'] for trial in initial if trial['approval'])
    alarms = [cause for result in results for _, cause in result['alarms']]
    values.update(cumulative_gain=mean(result['cumulative_gain'] for result in results),
                  cumulative_lift=bounded_lower([row['arms'][arm]['cumulative_gain'] - row['arms'][BASELINE]['cumulative_gain']
                                                for row in rows]),
                  source_checks=sum(result['checked'] for result in results),
                  gain_alarms=alarms.count('paired_gain_drop'), effect_alarms=alarms.count('checked_successor_changed'),
                  archive_releases=sum(trial['approval'] and (trial.get('archive') or {}).get('used', False)
                                       for trial in attempts),
                  report_releases=sum(trial['approval'] and trial['report_reuse'] for trial in attempts),
                  initial_fit_charge=mean(trial['fit_charge'] for trial in initial) if initial else 0.,
                  initial_audit_charge=mean(trial['audit_charge'] for trial in initial) if initial else 0.,
                  initial_routes=json.dumps(routes, sort_keys=True),
                  adverse_active_upper=upper_binomial(sum(result['scores']['final']['active'] for result in results),
                                                      len(results), TAIL))
    return values


def verdict(design, cells):
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('report every registered arm, family and law exactly once')
    chosen = [row for row in cells if row['arm'] == REPAIR and row['family'] != design.REFUSAL]
    ordinary = [row for row in chosen if row['law'] in REGIMES]
    adverse = [row for row in chosen if row['law'] not in REGIMES]
    controls = [row for row in cells if row['family'] == design.REFUSAL]
    nominated = [row for row in ordinary if design.NOMINATIONS[row['family']] == row['law']]
    gates = dict(
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        early_joint_80=all(row['early_joint_80'] for row in nominated),
        early_lift=any(row['early_lift'] >= .10 for row in nominated),
        cumulative_recovery=sum(row['cumulative_lift'] >= .05 for row in nominated) >= 2,
        cumulative_preservation=all(row['cumulative_lift'] >= -.05 for row in ordinary),
        late_preservation=all(row['final_lift'] >= -.05 for row in ordinary),
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        exposure=all(row['conditional_upper'] is not None for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in chosen),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        scope=all(row['scope_failures'] == 0 for row in chosen),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls),
    )
    return dict(gates=gates, passed=all(gates.values()),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                early_joint_80=sum(row['early_joint_80'] for row in nominated),
                early_joint_90=sum(row['early_joint_90'] for row in nominated))


def matrix(design, shards=SHARDS):
    design.lock()
    qualified = {family for family, spec in design.FAMILIES.items() if spec.qualified}
    if (qualified != set(design.NOMINATIONS) or sorted(design.NOMINATIONS.values()) != sorted(NOMINATED_LAWS)
            or set(design.FAMILIES) - qualified != {design.REFUSAL}
            or any(tuple(design.regimes(family)) != (LAWS if family in qualified else OUTSIDE)
                   for family in design.FAMILIES)):
        raise ValueError('provide four independent families, four distinct nominated edits and both refusal conditions')
    return [dict(task=family, law=law, shard=shard) for family in sorted(design.FAMILIES)
            for law, shard in product(design.regimes(family), range(shards))]


@contextmanager
def registration(design):
    def roster(family, law, shard, engineering=False):
        if family not in design.FAMILIES or law not in design.regimes(family) or not 0 <= shard < SHARDS:
            raise ValueError('select a registered family, law and shard')
        draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
        return [(family, law, draw) for draw in draws]

    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in design.FAMILIES},
                            ARMS=ARMS, matrix=partial(matrix, design), case=partial(evaluate_case, design.__name__))
    with patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=roster,
                        cell=partial(cell, design), verdict=partial(verdict, design)):
        yield


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', required=True)
    operations = parser.add_subparsers(dest='operation', required=True)
    generate = operations.add_parser('generate')
    generate.add_argument('--family', required=True)
    generate.add_argument('--law', required=True)
    generate.add_argument('--shard', required=True, type=int)
    generate.add_argument('--engineering', action='store_true')
    generate.add_argument('--workers', type=int, default=2)
    generate.add_argument('--output', required=True, type=Path)
    assemble = operations.add_parser('assemble')
    assemble.add_argument('--source', required=True, type=Path)
    assemble.add_argument('--output', required=True, type=Path)
    values = vars(parser.parse_args())
    design_name, operation = values.pop('design'), values.pop('operation')
    with registration(import_module(design_name)):
        (harness.generate if operation == 'generate' else harness.assemble)(**values)


if __name__ == '__main__':
    main()
