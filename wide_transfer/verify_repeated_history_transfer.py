"""Authenticate the protected learner before selecting the external families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import matched_pressure_transfer_external as disclosed
from wide_transfer import repeated_history_transfer_runner as study
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'repeated-history-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PRIOR = ROOT / 'wide_transfer/matched-pressure-witness-boundary-verification.json'
LIVE = ROOT / 'wide_transfer/repeated-history-assignment-live-development.csv'
RECEIPT = ROOT / 'wide_transfer/repeated-history-assignment-live-verification.json'
CASES = tuple((family, law, draw) for family in disclosed.FAMILIES for law in disclosed.regimes(family)
              for draw in (2276610, 2276611))
EXPLICIT = {'WIDE_TRANSFER_REPEATED_HISTORY_TRANSFER_FREEZE.md',
            '.github/workflows/wide-transfer-repeated-history-transfer-freeze.yml',
            *(path.relative_to(ROOT).as_posix() for path in (REPLAYS, PRIOR, LIVE, RECEIPT))}


def reproduce(identity):
    family, law, draw = identity
    row = study.compare(disclosed, identity, 'disclosed-repeated-history-readiness')
    source = json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    record = dict(family=family, law=law, draw=draw, evidence=sha256(source).hexdigest())
    if family == disclosed.REFUSAL:
        if any(arm != dict(refused=True, spent=0) for arm in row['arms'].values()):
            raise ValueError('authenticate refusal before the new tasks are selected')
        return dict(record, refused=True)
    if any(arm['paid_loss'] or arm['scope_failure'] for arm in row['arms'].values()):
        raise ValueError('protected readiness must preserve paid retreat and scope')
    checks = row['arms'][study.REPEATED]
    return dict(record, fits=len(checks['history_return']),
                approvals=sum(trial['approval'] and trial['route'] == study.live.TAG for trial in checks['trials']))


def readiness(rows):
    keys = {(row['family'], row['law'], row['draw']) for row in rows}
    if keys != set(CASES) or len(rows) != len(CASES):
        raise ValueError('require every prospective readiness history')
    if not any(row.get('approvals') for row in rows):
        raise ValueError('the replay must exercise a protected approval through the new discovery route')


def predecessor():
    witness, receipt = read_json(PRIOR), read_json(RECEIPT)
    digest = file_hash(LIVE)
    if (witness['histories'] != witness['byte_exact'] or witness['matched_draws'] != 7680
            or witness['report'] != 16951420342 or receipt['sha256'] != digest
            or receipt['byte_exact_rows'] != 960):
        raise ValueError('authenticate the availability diagnosis and live development before sealing')
    with LIVE.open(encoding='utf-8', newline='') as source:
        rows = list(DictReader(source))
    keys = {(r['family'], r['law'], int(r['draw']), r['arm']) for r in rows}
    target = disclosed.task_catalogue()[0].FORECAST
    roster = {(family, law, draw, arm) for family in disclosed.FAMILIES for law in disclosed.regimes(family)
              for draw in range(2276500, 2276516) for arm in (study.STEP, study.REPEATED)}
    if len(rows) != 960 or keys != roster:
        raise ValueError('require every paired live assessment')
    forecast = {(law, arm): [row for row in rows if (row['family'], row['law'], row['arm']) == (target, law, arm)]
                for law in REGIMES for arm in (study.STEP, study.REPEATED)}
    late = sum(min(mean(float(row[phase]) for row in forecast[law, study.REPEATED])
                   for phase in ('sampled', 'final')) >= .80 for law in REGIMES)
    lift = sum(mean(float(row['final']) for row in forecast[law, study.REPEATED])
               - mean(float(row['final']) for row in forecast[law, study.STEP]) >= .10 for law in REGIMES)
    if (late < 2 or lift < 2 or any(r['scope'] == 'True' or r['paid'] == 'True' for r in rows)
            or any(r['refused'] != 'True' or r['spent'] != '0' for r in rows if r['family'] == disclosed.REFUSAL)):
        raise ValueError('require the prospective disclosed live criteria before selecting new families')
    return dict(witness_report=witness['report_sha256'], live_assessment=digest, late_80=late, final_lift=lift)


def tracked_sources():
    indexed = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z']).decode().split('\0')
    return sorted(EXPLICIT | {name for name in indexed if name.endswith('.py') or
                             'requirements' in Path(name).name and name.endswith('.txt') or
                             Path(name).name in {'pyproject.toml', 'uv.lock'}})


def manifest(files):
    return dict(preceding=predecessor(), sources={name: file_hash(ROOT / name) for name in files})


def verify():
    expected = read_json(LOCK)
    if not EXPLICIT <= set(expected['sources']) or expected != manifest(expected['sources']):
        raise ValueError('the prospective learner or terminal credit evaluation changed')
    readiness(read_json(REPLAYS))
    return file_hash(LOCK)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare-replays', action='store_true')
    group.add_argument('--seal', action='store_true')
    group.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    if args.seal:
        readiness(read_json(REPLAYS))
        write_json(LOCK, manifest(tracked_sources()))
    else:
        digest = verify() if args.output else None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(reproduce, CASES))
        readiness(rows)
        if args.prepare_replays:
            write_json(REPLAYS, rows)
        elif rows != read_json(REPLAYS):
            raise ValueError('the hosted replay did not reproduce the frozen learner')
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=digest, replays=rows))
