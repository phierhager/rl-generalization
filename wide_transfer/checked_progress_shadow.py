"""Replay frozen assessment resets and count task outcomes paid at retreat."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import read_csv, write_csv
from online_split_audit import lower_mean
from wide_transfer import checked_progress_panel as design
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import RECOVERY
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.monitored_stage_counts import verified_shard


POINTS = ('initial', 'clock', 'final')


def replay(source, output):
    seal = design.lock()
    for path in sorted(source.rglob('*.jsonl.gz')):
        family, _, number = path.name.removesuffix('.jsonl.gz').rpartition('-')
        if family not in design.WITNESSES:
            continue
        target = output / (path.name.removesuffix('.jsonl.gz') + '.csv')
        if target.exists():
            continue
        rows = []
        for row in verified_shard(path, seal)[1]:
            law, draw = row['regime'], row['draw']
            if row['family'] != family or draw not in DRAWS[int(number)::design.SHARDS[family]]:
                raise ValueError(f'an unregistered draw reached the assessment replay in {path.name}')
            checkpoints = (row['checkpoints']['initial'], row['clock'], row['checkpoints'][str(RECOVERY)])
            floor = design.FAMILIES[family].baseline
            cache = {}
            seed = f'{design.NAMESPACE}:{family}:{draw}'
            for point, assessment in zip(POINTS, checkpoints, strict=True):
                key = assessment['policy']
                mode = 'stationary' if point == 'initial' else law
                if key is None:
                    replayed = dict(value=floor, shadow_value=floor, floor_dependent=0)
                else:
                    if (mode, key) not in cache:
                        record = row['learner']['records'][key]
                        cache[mode, key] = design.PANEL.score(family, mode, seed, record)
                    replayed = cache[mode, key]
                if replayed['value'] != assessment['value']:
                    raise ValueError(f'{point} assessment changed in {family}/{law} draw {draw}')
                rows.append(dict(family=family, regime=law, draw=draw, point=point, live=key is not None,
                                 value=replayed['value'], shadow_value=replayed['shadow_value'],
                                 at_floor=replayed['floor_dependent'], resets=ASSESSMENT_RESETS, lock=seal))
        output.mkdir(parents=True, exist_ok=True)
        write_csv(target, rows)


def summarize(source, output):
    seal = design.lock()
    cells = {(family, law, point): {} for family in design.WITNESSES for law in design.regimes(family) for point in POINTS}
    for path in sorted(source.glob('*.csv')):
        for row in read_csv(path):
            if row['lock'] != seal or int(row['resets']) != ASSESSMENT_RESETS:
                raise ValueError(f'mismatched assessment seal or resets in {path.name}')
            cohort = cells[row['family'], row['regime'], row['point']]
            draw = int(row['draw'])
            if draw not in DRAWS or draw in cohort:
                raise ValueError(f'duplicate or unregistered assessment in {path.name}')
            cohort[draw] = row
    tail = .05 / (3 * len(cells))
    result = []
    for (family, law, point), cohort in cells.items():
        if set(cohort) != set(DRAWS):
            raise ValueError(f'missing original assessments in {family}/{law}/{point}')
        live = [row for row in cohort.values() if row['live'] == 'True']
        payout = [float(row['shadow_value']) for row in cohort.values()]
        retained = [1 - int(row['at_floor']) / ASSESSMENT_RESETS for row in cohort.values()]
        released = [1 - int(row['at_floor']) / ASSESSMENT_RESETS for row in live]
        result.append(dict(family=family, regime=law, checkpoint=point, draws=len(cohort), live=len(live),
                           protected_value=mean(float(row['value']) for row in cohort.values()),
                           shadow_value=mean(payout), shadow_value_lower=lower_mean(payout, tail),
                           shadow_loss=1 - mean(retained), shadow_loss_upper=1 - lower_mean(retained, tail),
                           conditional_shadow_loss=(1 - mean(released)) if released else None,
                           conditional_shadow_loss_upper=(1 - lower_mean(released, tail)) if released else None))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='mode', required=True)
    for mode in ('replay', 'summarize'):
        operation = actions.add_parser(mode)
        operation.add_argument('--source', type=Path, required=True)
        operation.add_argument('--output', type=Path, required=True)
    options = vars(parser.parse_args())
    run = replay if options.pop('mode') == 'replay' else summarize
    run(**options)
