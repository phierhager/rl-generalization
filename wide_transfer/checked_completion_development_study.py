"""Register paired protected-completion development on two disclosed mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer import merge_completion_development as merge
from wide_transfer import triangulation_public_structure_development as split
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


FAMILIES, LAWS = ('split', 'merge'), (*merge.ORDINARY, *merge.ADVERSE)
NAMESPACE = 'sealed-two-mechanism-completion-v1'
DRAWS, ENGINEERING, SHARDS = tuple(range(2194000, 2194160)), 2193999, 2
TAIL = .05 / (3 * len(FAMILIES) * len(LAWS))
LOCK = ROOT / 'wide_transfer/checked-completion-development-lock.json'
SOURCES = (
    'WIDE_TRANSFER_CHECKED_COMPLETION_DEVELOPMENT_PROTOCOL.md',
    '.github/workflows/wide-transfer-checked-completion-development.yml',
    'wide_transfer/checked_completion_development_study.py',
    'wide_transfer/completion_pressure.py',
    'wide_transfer/merge_completion_development.py',
    'wide_transfer/triangulation_public_structure_development.py',
    'wide_transfer/irreversible_graph_discovery_development.py',
    'wide_transfer/triangulation_terminal_structure_development.py',
    'wide_transfer/reply_composition_external_tasks.py',
    'wide_transfer/escalated_evidence_external_tasks.py',
    'wide_transfer/escalated-evidence-external-lock.json',
    'wide_transfer/reply-composition-external-lock.json',
    'wide_transfer/recurrent-replication-native-requirements.txt',
    'wide_transfer/readout-boundary-native-requirements.txt',
    'wide_transfer/renewal-readout-native-requirements.txt',
    'wide_transfer/guarded-native-requirements.txt',
)


def manifest():
    return {name: file_hash(ROOT / name) for name in SOURCES}


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the checked completion study no longer matches its registration')
    return file_hash(LOCK)


def matrix():
    return [dict(family=family, law=law, shard=shard)
            for family, law, shard in product(FAMILIES, LAWS, range(SHARDS))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in LAWS or not 0 <= shard < SHARDS:
        raise ValueError('select a registered completion family, law and shard')
    return [(family, law, draw) for draw in ((ENGINEERING,) if engineering else DRAWS[shard::SHARDS])]


def case(identity):
    family, law, draw = identity
    if family == 'split':
        row = split.cell(law, draw, early_stop=True, cohort=NAMESPACE, challenge=True)
        deployed = row.get('deployed', 0)
        evidence = dict(gain=row['gain'], faithful=deployed - row.get('assessment_mismatch', 0),
                        releases=deployed, unseen=row.get('unseen_tree_deployed', 0),
                        harm=row['assessment_harms'], current_trace=row.get('fit_mismatch') == 0,
                        neutral_approved=row['approved'], graph_charge=row['graph_spent'],
                        fitting_charge=row.get('fit_spent', 0), entry_charge=row.get('confirmation_spent', 0))
    else:
        row = merge.fit_and_check(law, draw, NAMESPACE)
        evidence = dict(gain=row['oracle_gain'], faithful=row['faithful'], releases=row['proposed'],
                        unseen=row['untrained'], harm=row['harms'], current_trace=row['graph_remaining'] > 0,
                        neutral_approved=row['neutral_approved'], graph_charge=row['graph_charge'],
                        fitting_charge=row['fit_charge'], entry_charge=row['entry_charge'])
    return dict(family=family, law=law, draw=draw, **evidence, released=bool(row['released']),
                candidate_only_release=bool(row['candidate_only_release']),
                **{field: row[field] for field in ('assessment_contexts', 'pressure_candidate_losses',
                                                   'pressure_sentinel_losses', 'pressure_charge', 'reward_models')})


def names(output, group):
    target = output / ('{}-{}-{}.jsonl.gz'.format(*group))
    return target, target.with_suffix('.json')


def generate(family, law, shard, output, engineering, workers):
    signature, identities = lock(), roster(family, law, shard, engineering)
    output.mkdir(parents=True, exist_ok=True)
    target, receipt = names(output, (family, law, shard))
    with ProcessPoolExecutor(max_workers=workers) as pool, compressed_records(target) as emit:
        for item in pool.map(case, identities):
            emit(item)
    write_json(receipt, dict(lock=signature, sha256=file_hash(target), draws=len(identities)))


def summarize(family, law, rows):
    gains = [row['gain'] for row in rows]
    if any(not -1. <= gain <= 1. + 1e-12 for gain in gains):
        raise ValueError('a normalized gain escaped its registered bounds')
    released = [row for row in rows if row['released']]
    raw_harms = sum(bool(row['harm']) for row in rows)
    harm_upper = upper_binomial(raw_harms, len(rows), TAIL)
    harm_when_released = upper_binomial(sum(bool(row['harm']) for row in released), len(released), TAIL)
    refused_adverse = upper_binomial(len(released), len(rows), TAIL)
    lower_gain = paired_lower([min(gain, 1.) for gain in gains], TAIL)
    return dict(family=family, law=law, draws=len(rows), gain=mean(gains), gain_lower=lower_gain,
                joint_80=harm_when_released is not None and max(harm_when_released, harm_upper) <= .05 and lower_gain >= .80,
                joint_90=harm_when_released is not None and max(harm_when_released, harm_upper) <= .05 and lower_gain >= .90,
                raw_harm_draws=raw_harms, harm_upper=harm_upper, harm_when_released=harm_when_released,
                approved=sum(row['neutral_approved'] for row in rows), released=len(released),
                adverse_release_upper=refused_adverse if law in merge.ADVERSE else None,
                candidate_only=sum(row['candidate_only_release'] for row in rows),
                sentinel_rejections=sum(row['candidate_only_release'] and not row['released'] for row in rows),
                pressure_candidate_losses=sum(row['pressure_candidate_losses'] for row in rows),
                pressure_sentinel_losses=sum(row['pressure_sentinel_losses'] for row in rows),
                faithful=sum(row['faithful'] for row in rows), deployed=sum(row['releases'] for row in rows),
                unseen=sum(row['unseen'] for row in rows),
                mean_pre_assessment_interactions=mean(sum(row[key] for key in ('graph_charge','fitting_charge',
                                                                               'entry_charge','pressure_charge'))
                                                      for row in rows))


def assemble(source, output):
    signature, rows, receipts = lock(), {}, []
    paths = tuple(source.rglob('*.jsonl.gz'))
    files = {path.name: path for path in paths}
    jobs = matrix()
    expected = {names(source, (job['family'], job['law'], job['shard']))[0].name for job in jobs}
    if len(paths) != len(files) or set(files) != expected:
        raise ValueError('exactly one artifact is required for every registered completion shard')
    for job in jobs:
        family, law, shard = (job[key] for key in ('family', 'law', 'shard'))
        target = files[names(source, (family, law, shard))[0].name]
        entry = read_json(target.with_suffix('.json'))
        identities = roster(family, law, shard)
        if entry != dict(lock=signature, sha256=file_hash(target), draws=len(identities)):
            raise ValueError(f'completion shard digest changed for {target.name}')
        records = rows.setdefault((family, law), [])
        for identity, row in zip(identities, read_records(target), strict=True):
            if identity != tuple(row[name] for name in ('family', 'law', 'draw')):
                raise ValueError('completion shard contains an unregistered identity')
            records.append(row)
        receipts.append(dict(job, **entry))
    cells = [summarize(*key, value) for key, value in sorted(rows.items())]
    ordinary = [row for row in cells if row['law'] in merge.ORDINARY]
    adverse = [row for row in cells if row['law'] in merge.ADVERSE]
    gates = dict(ordinary_joint_80=all(row['joint_80'] for row in ordinary),
                 adverse_abstention=all(row['adverse_release_upper'] <= .05 for row in adverse),
                 pressure_adds_detection=all(any(row['family'] == family and row['sentinel_rejections'] > 0
                                                 for row in adverse) for family in FAMILIES),
                 faithful_completions=all(row['faithful'] == row['deployed'] for row in ordinary),
                 limited_experience=all(row['mean_pre_assessment_interactions'] <= 16000 for row in ordinary))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', dict(gates=gates, passed=all(gates.values()),
                                            joint_80=sum(row['joint_80'] for row in ordinary),
                                            joint_90=sum(row['joint_90'] for row in ordinary)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='operation', required=True)
    actions.add_parser('matrix')
    generate_args = actions.add_parser('generate')
    generate_args.add_argument('--family', required=True)
    generate_args.add_argument('--law', required=True)
    generate_args.add_argument('--shard', type=int, required=True)
    generate_args.add_argument('--output', type=Path, required=True)
    generate_args.add_argument('--engineering', action='store_true')
    generate_args.add_argument('--workers', type=int, default=2)
    assemble_args = actions.add_parser('assemble')
    assemble_args.add_argument('--source', type=Path, required=True)
    assemble_args.add_argument('--output', type=Path, required=True)
    settings = vars(parser.parse_args())
    task = settings.pop('operation')
    if task == 'matrix':
        import json
        lock()
        print(json.dumps({'include': matrix()}))
    else:
        {'generate': generate, 'assemble': assemble}[task](**settings)


if __name__ == '__main__':
    main()
