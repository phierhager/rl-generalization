"""Measure candidate quality and release availability from the original archive."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import read_csv, write_csv
from wide_transfer import checked_progress_panel as design
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import EARLY, RECOVERY
from wide_transfer.live_response_mechanisms import ALARMS
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.oracle_bracket import compare
from wide_transfer.study import ticket_at


def fields(row):
    learned, edit, finish = row['learner'], row['switch'], row['cutoff']
    initial, final = row['checkpoints']['initial'], row['checkpoints'][str(RECOVERY)]
    clock, stages = row['clock'], row['mechanism']
    before = ticket_at(learned['tickets'], edit - 1) is not None
    in_regime = [entry for entry in learned['progress_repairs'] if edit <= entry['start'] <= finish] if 'progress_repairs' in learned else []
    first_repair = stages['repair'] or {}
    first_fit = stages['initial'] or {}
    return dict(
        initial_reward=first_fit.get('goals', 0) > 0,
        initial_certificate=initial['policy'] is not None,
        initial_return=initial['value'],
        bank_initial=first_fit.get('bank_value'),
        bank_repair=first_repair.get('bank_value'),
        before=before,
        early_alarm=any(edit < event['time'] <= edit + EARLY and event['stage'] in ALARMS for event in learned['alarms']),
        alarm_before=any(event['time'] < edit and event['stage'] in ALARMS for event in learned['alarms']),
        paid_loss=learned['paid']['loss'],
        task_commands=learned['paid']['task_commands'],
        attempted=bool(in_regime),
        checked=stages['progress_repair_checked'],
        offered=stages['progress_repair_offered'],
        positive=any((entry['absolute_gain'] or 0) > 0 for entry in in_regime),
        relative=any(entry['relative'] for entry in in_regime),
        released=stages['progress_repair_released'],
        sampled_progress=stages['progress_sampled'],
        final_progress=stages['progress_final'],
        audited_interactions=sum(entry['finish'] - entry['start'] for entry in in_regime),
        witness=row['attainable_oracle']['lower'],
        clock_return=clock['value'], clock_live=clock['policy'] is not None,
        final_return=final['value'], final_live=final['policy'] is not None,
    )


def read_family(root, family, seal):
    cohorts = defaultdict(dict)
    count = design.SHARDS[family]
    for shard in range(count):
        source, = root.rglob(f'{family}-{shard}.jsonl.gz')
        expected = {(law, draw) for law in design.regimes(family) for draw in DRAWS[shard::count]}
        for row in verified_shard(source, seal)[1]:
            law, draw = row['regime'], row['draw']
            if row['family'] != family or (law, draw) not in expected:
                raise ValueError(f'unregistered qualification row {family} {law} {draw}')
            expected.remove((law, draw))
            cohorts[law][draw] = fields(row)
        if expected:
            raise ValueError(f'incomplete qualification shard {source.name}')
    return cohorts


def summarize(cohort, family, law, floor):
    out = dict(family=family, regime=law, draws=len(cohort))
    counts = ('initial_reward', 'initial_certificate', 'before', 'early_alarm', 'alarm_before', 'paid_loss', 'attempted',
              'checked', 'offered', 'positive', 'relative', 'released', 'sampled_progress', 'final_progress',
              'clock_live', 'final_live')
    for field in counts:
        out[field] = sum(record[field] for record in cohort)
    for field in ('initial_return', 'bank_initial', 'bank_repair', 'audited_interactions', 'task_commands', 'witness',
                  'clock_return', 'final_return'):
        values = [row[field] for row in cohort if row[field] is not None]
        out[field] = mean(values) if values else None
    out['timely_alarm_on_live'] = sum(row['before'] and row['early_alarm'] for row in cohort)
    for checkpoint in ('clock', 'final'):
        live = [row[f'{checkpoint}_return'] for row in cohort if row[f'{checkpoint}_live']]
        out[f'{checkpoint}_return_if_live'] = mean(live) if live else None
        if any(not row[f'{checkpoint}_live'] and not isclose(row[f'{checkpoint}_return'], floor) for row in cohort):
            raise ValueError('an unlicensed checkpoint did not retreat')
    return out


def study(source, oracle_bounds, primary, output):
    original = {(row['family'], row['regime']): row for row in read_csv(primary) if row['qualified'] == 'True'}
    bounds = {row['regime']: row for row in read_csv(oracle_bounds) if row['information'] == 'previous_regime'}
    stages, changes, comparisons = [], [], []
    seal = design.lock()
    for family in design.WITNESSES:
        floor = design.FAMILIES[family].baseline
        cohorts = read_family(source, family, seal)
        for law in design.regimes(family):
            cohort = [cohorts[law][draw] for draw in DRAWS]
            stages.append(summarize(cohort, family, law, floor))
            witness = [row['witness'] for row in cohort]
            unit = [1.] * len(cohort)
            for clock in ('clock', 'final'):
                score = [row[f'{clock}_return'] for row in cohort]
                live = [row[f'{clock}_live'] for row in cohort]
                quality = [1. if active else floor for active in live]
                availability = [value if active else 1. for active, value in zip(live, score, strict=True)]
                for replace, values in (('policy_quality', quality), ('availability', availability)):
                    bound = compare(values, witness, unit, floor, .8, .05 / (design.PANEL.qualified * 4))
                    changes.append(dict(family=family, regime=law, checkpoint=clock, perfect=replace, draws=len(cohort),
                                        live=sum(live), payout=mean(score), optimistic_payout=mean(values),
                                        witness=mean(witness), margin_upper=bound.target_margin_upper, shortfall=bound.shortfall))
                if family != 'latent_collateral_allocation':
                    continue
                upper = float(bounds[law]['oracle_payout_upper'])
                official = original[family, law]
                for target in (80, 90):
                    tail = .05 / (3 * 2 * 2 * len(bounds))
                    attainable = compare(score, witness, unit, floor, target / 100, tail)
                    relaxed = compare(score, [floor] * len(cohort), [upper] * len(cohort), floor, target / 100, tail)
                    comparisons.append(dict(family=family, regime=law, checkpoint=clock, target=target,
                                            draws=len(cohort), payout=mean(score), expected_oracle_upper=upper,
                                            margin_lower=relaxed.target_margin_lower,
                                            margin_upper=attainable.target_margin_upper,
                                            feasible_gain_lower=attainable.feasible_gain_lower,
                                            gain_pass=relaxed.target_margin_lower >= 0 and attainable.feasible_gain_lower > 0,
                                            gain_shortfall=attainable.shortfall,
                                            primary_gain_pass=official[f'{clock}_oracle_{target}_pass']=='True',
                                            qualified_harm=official['risk_pass']=='True'))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'bottlenecks.csv', stages)
    write_csv(output / 'headroom.csv', changes)
    write_csv(output / 'collateral-alternate-oracle.csv', comparisons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('source', 'oracle-bounds', 'primary', 'output'):
        parser.add_argument(f'--{argument}', required=True, type=Path)
    study(**vars(parser.parse_args()))
