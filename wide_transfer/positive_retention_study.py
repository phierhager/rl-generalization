"""Freeze and reproduce the disclosed absolute-retention comparison on GitHub."""

import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import repeat_assurance_panel as tasks
from wide_transfer.positive_retention_development import MENUS, PANEL_LAWS, SHARDS, report
from wide_transfer.verify import ROOT


OFFSET = 28
MIN_DYNAMICS_CASES, MIN_RETAINED_SHARE, MIN_GAIN_LIFT = 6, .50, .10
REJECTIONS = ('budget', 'probe_loss', 'ordinary_audit')
LOCK = ROOT / 'wide_transfer' / 'positive-retention-development-lock.json'
RECEIPTS = 'wide_transfer/repeat-assurance-signed-source-receipts.csv'
FAMILIES = tuple(family for family, spec in tasks.FAMILIES.items() if spec.qualified)
SOURCES = (
    '.github/workflows/wide-transfer-positive-retention-development.yml',
    'WIDE_TRANSFER_POSITIVE_RETENTION_DEVELOPMENT.md',
    RECEIPTS,
    'wide_transfer/challenge_lease_bound.py',
    'wide_transfer/positive_retention_development.py',
    'wide_transfer/positive_retention_study.py',
    'wide_transfer/repeat_assurance_test_power.py',
)


def manifest():
    return dict(source_task_lock=tasks.lock(), original_run=48864261281, draw_offset=OFFSET, shards=SHARDS,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def verified_design():
    lock = read_json(LOCK)
    if lock != manifest():
        raise ValueError('the assay study source or roster changed after registration')
    return lock


def prepare(family, destination):
    checked = destination / 'verified'
    checked.mkdir(parents=True, exist_ok=True)
    cache = {}
    original = {(v['family'], int(v['shard'])): v for v in read_csv(ROOT / RECEIPTS)}
    seal = tasks.lock()
    for shard in range(SHARDS):
        row = original[family, shard]
        stem = f'{family}-{shard}'
        name = f'repeat-assurance-shard-{stem}'
        received = destination / name
        payload, manifest_path = received / f'{stem}.jsonl.gz', received / f'{stem}.jsonl.json'
        receipt = read_json(manifest_path)
        if (file_hash(payload) != row['payload_sha256'] or receipt['sha256'] != row['payload_sha256']
                or receipt['lock'] != seal or receipt['rows'] != int(row['matched_cases'])):
            raise ValueError(f'the downloaded shard differs from the signed qualification payload: {name}')
        # Repackage the extracted files for the shared reader after verifying the original payload digest.
        local = checked / f'{stem}.zip'
        with ZipFile(local, 'w') as staging:
            staging.write(payload, payload.name)
            staging.write(manifest_path, manifest_path.name)
        cache[name] = dict(path=str(local), id=int(row['artifact']), bytes=local.stat().st_size, sha256=file_hash(local))
    path = checked / 'cache.json'
    write_json(path, cache)
    return path


def score(root, output):
    sources = list(root.rglob('*.csv'))
    paths = {path.stem: path for path in sources}
    if len(sources) != len(FAMILIES) or set(paths) != set(FAMILIES):
        raise ValueError('the retained policies need one report from every registered family')
    records, outcomes = [], defaultdict(dict)
    for family in FAMILIES:
        expected = {tasks.DRAWS[OFFSET * tasks.SHARDS[family] + shard] for shard in range(SHARDS)}
        for row in read_csv(paths[family]):
            draw, law, menu = int(row['draw']), row['law'], row['menu']
            if row['family'] != family or draw not in expected or law not in PANEL_LAWS or menu not in MENUS:
                raise ValueError('a retention receipt has the wrong draw, reset law, or test menu')
            group = outcomes[family, law, draw]
            if menu in group:
                raise ValueError('a retention candidate was assessed twice under one menu')
            if row['disposition'] not in (*REJECTIONS, 'approved') or (row['approved'] == 'True') != (row['disposition'] == 'approved'):
                raise ValueError('every retention receipt needs an approval or rejection reason')
            if row['approved'] == 'True' and (row['required'] != row['pressure_resets']
                    or row['probe_loss'] != 'False' or row['ordinary_audit_loss'] != 'False'
                    or float(row['positive_gain_lower']) <= 0. or int(row['charged']) > int(row['interaction_reserve'])):
                raise ValueError('an approved controller missed its absolute bound or gain evidence')
            group[menu] = row
            records.append(row)
    if any(set(group) != set(MENUS) for group in outcomes.values()):
        raise ValueError('the two menus must test the same fixed candidates')
    cases = []
    for family in FAMILIES:
        for law in PANEL_LAWS:
            rows = [group for (name, label, _), group in outcomes.items() if (family, law) == (name, label)]
            for menu in MENUS:
                assessment = [group[menu] for group in rows]
                cases.append(dict(family=family, law=law, menu=menu, eligible=len(assessment),
                                  approved=sum(row['approved'] == 'True' for row in assessment),
                                  service_raw_losses=sum(row['any_service_raw_loss'] == 'True' for row in assessment),
                                  offered_oracle_share=sum(float(row['service_oracle_gain_share']) for row in assessment)
                                  / len(assessment) if assessment else 0.,
                                  **{f'{reason}_rejections': sum(row['disposition'] == reason for row in assessment)
                                     for reason in REJECTIONS}))
    indexed = {(row['family'], row['law'], row['menu']): row for row in cases}
    passes = []
    for family in FAMILIES:
        new, old = (indexed[family, 'dynamics', menu] for menu in ('isolated', 'registered'))
        if (new['eligible'] >= MIN_DYNAMICS_CASES and new['approved'] >= MIN_RETAINED_SHARE * new['eligible']
                and new['offered_oracle_share'] - old['offered_oracle_share'] >= MIN_GAIN_LIFT):
            passes.append(family)
    adverse_release = sum(row['approved'] for row in cases if row['law'] == 'aliased')
    losses = sum(row['service_raw_losses'] for row in cases)
    verdict = dict(dynamics_component_pass=passes, aliased_approvals=adverse_release, assessed_raw_losses=losses,
                   passed=len(passes) == len(FAMILIES) and adverse_release == losses == 0)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', records)
    write_csv(output / 'cells.csv', cases)
    write_json(output / 'verdict.json', verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('seal')
    run = commands.add_parser('run')
    run.add_argument('--family', choices=FAMILIES, required=True)
    run.add_argument('--input', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    assemble = commands.add_parser('assemble')
    assemble.add_argument('--input', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    if options.operation == 'seal':
        write_json(LOCK, manifest())
    else:
        verified_design()
        if options.operation == 'run':
            report(prepare(options.family, options.input), options.output, 2, offset=OFFSET, families=(options.family,))
        else:
            score(options.input, options.output)


if __name__ == '__main__':
    main()
