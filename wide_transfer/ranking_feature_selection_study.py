"""Reproduce the preregistered pure-law feature selection comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer import local_effect_composition_study as statistics
from wide_transfer import ranking_feature_selection as trial
from wide_transfer import relative_report_order_development as relative
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


SHARDS, TAIL = 8, .0005
LOCK = ROOT/'wide_transfer/ranking-feature-selection-lock.json'
SOURCES = ('WIDE_TRANSFER_RANKING_FEATURE_SELECTION.md', '.github/workflows/wide-transfer-ranking-feature-selection.yml',
           'wide_transfer/ranking_feature_selection.py', 'wide_transfer/ranking_feature_selection_study.py',
           'wide_transfer/relative_report_order_development.py', 'wide_transfer/pooled_source_window_development.py',
           'wide_transfer/compact_readout_development.py', 'wide_transfer/local_effect_composition_study.py',
           'wide_transfer/composable-effect-external-lock.json', 'wide_transfer/observed-effect-external-lock.json',
           'wide_transfer/relative-report-order-development.jsonl.gz')


def signature():
    return {file: file_hash(ROOT/file) for file in SOURCES}


def seal():
    if read_json(LOCK) != signature():
        raise ValueError('the registered evidence comparison changed')
    return file_hash(LOCK)


def roster(task, law, shard, engineering=False):
    if task not in trial.FAMILIES or law not in trial.LAWS or not 0 <= shard < SHARDS:
        raise ValueError('each shard needs a registered task and law')
    draws = (trial.ENGINEERING,) if engineering else trial.DRAWS[shard::SHARDS]
    return [(task, law, seed) for seed in draws]


def generate(family, law, shard, output, engineering=False, workers=2):
    lock = seal()
    identities = roster(family, law, shard, engineering)
    output.mkdir(parents=True, exist_ok=True)
    path = output/f'{family}-{law}-{shard}.jsonl.gz'
    with ProcessPoolExecutor(max_workers=workers) as pool, compressed_records(path) as emit:
        for row in pool.map(trial.case, identities):
            emit(row)
    write_json(path.with_suffix('.json'), dict(lock=lock, sha256=file_hash(path), draws=len(identities)))


def cell(rows, arm):
    records = [row['arms'][arm] for row in rows]
    offers = [row['offered'] for row in records]
    active = [row for row in records if row['approved']]
    losses = sum(row['losses'] > 0 for row in active)
    comparison = [row['arms'][trial.ARMS[0]]['offered'] for row in rows]
    return dict(family=rows[0]['family'], task=rows[0]['task'], law=rows[0]['law'], arm=arm, draws=len(rows),
                active=len(active), checked_both=sum(row['supported'] == 2 for row in records),
                order_proposed=sum((row['mode'] or '').startswith(relative.TAG) for row in records),
                order_released=sum((row['mode'] or '').startswith(relative.TAG) for row in active),
                mean_offer=mean(offers), mean_raw_gain=mean(record['raw_gain'] for record in records),
                harm_draws=losses, harm_upper=upper_binomial(losses, len(active), TAIL) if active else None,
                unconditional_upper=upper_binomial(losses, len(rows), TAIL),
                lift_lower=statistics.bounded_lower([gain-other for gain, other in zip(offers, comparison, strict=True)]),
                oracle_80=statistics.bounded_lower([gain-.80 for gain in offers]) > 0.,
                oracle_90=statistics.bounded_lower([gain-.90 for gain in offers]) > 0.)


def verdict(cells):
    selected = [row for row in cells if row['arm'] == 'evidence_selected']
    must_improve = [row for row in selected if row['task'] == 'ranking']
    must_preserve = [row for row in selected if row['task'] == 'sampling']
    if not len(must_improve) == len(must_preserve) == len(trial.LAWS):
        raise ValueError('the primary comparison must include both rosters')
    safety = all(row['harm_upper'] is not None and row['harm_upper'] <= .05 for row in selected)
    lift = all(row['lift_lower'] >= .10 for row in must_improve)
    preservation = all(row['lift_lower'] >= -.05 for row in must_preserve)
    main = sum(row['oracle_80'] and (row['harm_upper'] or 1.) <= .05 for row in must_improve)
    return dict(passed=safety and lift and preservation and main==len(must_improve), safety=safety,
                paired_lift=lift, preservation=preservation, ranking_joint_80=main,
                ranking_joint_90=sum(row['oracle_90'] and (row['harm_upper'] or 1.) <= .05 for row in must_improve))


def assemble(source, output):
    lock = seal()
    members = list(source.rglob('*.jsonl.gz'))
    files = {path.name:path for path in members}
    jobs = trial.matrix(SHARDS)
    if len(members) != len(jobs) or set(files) != {f"{j['task']}-{j['law']}-{j['shard']}.jsonl.gz" for j in jobs}:
        raise ValueError('provide every signed shard exactly once')
    by_cell, receipts = {}, []
    for job in jobs:
        task, law, shard = (job[name] for name in ('task','law','shard'))
        path = files[f'{task}-{law}-{shard}.jsonl.gz']
        expected = roster(task,law,shard)
        receipt = read_json(path.with_suffix('.json'))
        if receipt != dict(lock=lock, sha256=file_hash(path), draws=len(expected)):
            raise ValueError(f'wrong source receipt for {path.name}')
        rows = by_cell.setdefault((task,law), [])
        for identity,row in zip(expected,read_records(path),strict=True):
            if ((row['task'],row['law'],row['draw']) != identity
                    or row['family'] != trial.FAMILIES[task].MEMORY_FAMILY or set(row['arms']) != set(trial.ARMS)):
                raise ValueError('the paired source must preserve its roster')
            rows.append(row)
        receipts.append(dict(job,**receipt))
    cells = [cell(sorted(rows, key=lambda row:row['draw']),arm) for _,rows in sorted(by_cell.items())
             for arm in trial.ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv',cells)
    write_csv(output/'source-receipts.csv',receipts)
    write_json(output/'verdict.json',verdict(cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation',required=True)
    run = operations.add_parser('generate')
    run.add_argument('--family',required=True)
    run.add_argument('--law',required=True)
    run.add_argument('--shard',required=True,type=int)
    run.add_argument('--engineering',action='store_true')
    run.add_argument('--workers',type=int,default=2)
    run.add_argument('--output',type=Path,required=True)
    report = operations.add_parser('assemble')
    report.add_argument('--source',type=Path,required=True)
    report.add_argument('--output',type=Path,required=True)
    values=vars(parser.parse_args())
    (generate if values.pop('operation')=='generate' else assemble)(**values)
