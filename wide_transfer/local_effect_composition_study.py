"""Run and verify the paired development study of spatially local action effects."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer import local_effect_composition as study
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


FAMILIES = 'current', 'prior'
ARMS = 'navigation', 'local_effect'
SHARDS, TAIL = 8, .0005
DIFFERENCE_BOUND = 1.3
LOCK = ROOT/'wide_transfer/local-effect-composition-lock.json'
SOURCES = ('WIDE_TRANSFER_LOCAL_EFFECT_DEVELOPMENT.md', 'wide_transfer/local_effect_composition.py',
           'wide_transfer/local_effect_composition_study.py', '.github/workflows/wide-transfer-local-effect-development.yml',
           'wide_transfer/observed-effect-external-lock.json', 'wide_transfer/interventional-motion-external-lock.json')


def signature():
    return {name: file_hash(ROOT/name) for name in SOURCES}


def lock():
    if read_json(LOCK) != signature():
        raise ValueError('the local-effect development comparison changed after registration')
    return file_hash(LOCK)


def matrix():
    return [dict(family=family, law=law, shard=shard) for family, law, shard in product(FAMILIES, study.LAWS, range(SHARDS))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in study.LAWS or not 0 <= shard < SHARDS:
        raise ValueError('a source must select a registered family, law and shard')
    return [(family, law, draw) for draw in ((study.ENGINEERING,) if engineering else study.DRAWS[shard::SHARDS])]


def generate(family, law, shard, output, engineering, workers):
    sealed, expected = lock(), roster(family, law, shard, engineering)
    output.mkdir(parents=True, exist_ok=True)
    target = output/f'{family}-{law}-{shard}.jsonl.gz'
    with ProcessPoolExecutor(max_workers=workers) as pool, compressed_records(target) as emit:
        for row in pool.map(study.case, expected):
            emit(row)
    write_json(target.with_suffix('.json'), dict(lock=sealed, sha256=file_hash(target), draws=len(expected)))


def bounded_lower(values):
    return DIFFERENCE_BOUND*paired_lower([value/DIFFERENCE_BOUND for value in values], TAIL)


def cell(rows, arm):
    outcomes = [row['arms'][arm] for row in rows]
    offered = [outcome['offered'] for outcome in outcomes]
    active = [outcome for outcome in outcomes if outcome['audit'].get('status') == 'approved']
    harm = sum(outcome['losses'] > 0 for outcome in active)
    risk = upper_binomial(harm, len(active), TAIL) if active else None
    comparison = [row['arms'][ARMS[0]]['offered'] for row in rows]
    lift = bounded_lower([value-other for value, other in zip(offered, comparison, strict=True)])
    return dict(family=rows[0]['family'], law=rows[0]['law'], arm=arm, draws=len(rows), available=len(active),
                supported=sum(bool(row['learned']) for row in rows), mean_raw_gain=mean(row['raw_gain'] for row in outcomes),
                mean_gain=mean(offered), lift_lower=lift, risk_upper=risk,
                unconditional_upper=upper_binomial(harm, len(rows), TAIL), harm_draws=harm,
                raw_loss_episodes=sum(row['losses'] for row in outcomes),
                oracle_80=bounded_lower([value-.80 for value in offered]) > 0,
                oracle_90=bounded_lower([value-.90 for value in offered]) > 0)


def assemble(source, output):
    sealed, rows, receipts = lock(), {}, []
    paths = list(source.rglob('*.jsonl.gz'))
    files = {path.name: path for path in paths}
    jobs = matrix()
    names = {f"{item['family']}-{item['law']}-{item['shard']}.jsonl.gz" for item in jobs}
    if len(paths) != len(files) or set(files) != names:
        raise ValueError('every registered development shard is required exactly once')
    for job in jobs:
        family, law, shard = (job[key] for key in ('family','law','shard'))
        identities = roster(family, law, shard)
        path = files[f'{family}-{law}-{shard}.jsonl.gz']
        receipt = read_json(path.with_suffix('.json'))
        if receipt != dict(lock=sealed, sha256=file_hash(path), draws=len(identities)):
            raise ValueError(f'{path.name} changed after execution')
        _, role = study.settings(family)
        entries = rows.setdefault((family, law), [])
        for (_, _, draw), row in zip(identities, read_records(path), strict=True):
            if (row['family'], row['law'], row['draw']) != (role, law, draw):
                raise ValueError('the authenticated source displaced a registered draw')
            entries.append(row)
        receipts.append(dict(job, **receipt))
    cells = [cell(rows[key], arm) for key in sorted(rows) for arm in ARMS]
    added = [row for row in cells if row['arm']==ARMS[-1] and row['family']==study.modern.STENCIL]
    comparison = [row for row in cells if row['arm']==ARMS[-1] and row['family']==study.previous.TRACK]
    if len(added) != len(study.LAWS) or len(comparison) != len(study.LAWS):
        raise ValueError('each arm must have its results for all ordinary laws')
    gain = all(row['lift_lower'] >= .20 for row in added)
    preserved = all(row['lift_lower'] >= -.05 for row in comparison)
    safety = all(row['risk_upper'] is not None and row['risk_upper'] <= .05 for row in added)
    oracle = sum(row['oracle_80'] and row['risk_upper'] is not None and row['risk_upper'] <= .05 for row in added)
    target_90 = sum(row['oracle_90'] and row['risk_upper'] is not None and row['risk_upper'] <= .05 for row in added)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv', cells)
    write_csv(output/'source-receipts.csv', receipts)
    write_json(output/'verdict.json', dict(gain_lift=gain, preservation=preserved, conditional_harm=safety,
                                          joint_80=oracle, joint_90=target_90, passed=gain and preserved and oracle==len(added)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    shard = commands.add_parser('generate')
    shard.add_argument('--family', required=True)
    shard.add_argument('--law', required=True)
    shard.add_argument('--shard', required=True, type=int)
    shard.add_argument('--engineering', action='store_true')
    shard.add_argument('--workers', type=int, default=2)
    shard.add_argument('--output', required=True, type=Path)
    report = commands.add_parser('assemble')
    report.add_argument('--source', required=True, type=Path)
    report.add_argument('--output', required=True, type=Path)
    namespace = vars(parser.parse_args())
    (generate if namespace.pop('command') == 'generate' else assemble)(**namespace)
