"""Authenticate the full protected learner and probe schedule before task selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import clock_pressure_transfer_external as current
from wide_transfer import matched_pressure_ordinals_development as development
from wide_transfer import matched_pressure_transfer_runner as study
from wide_transfer.verify import ROOT


BASE = 'matched-pressure-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
REPORT = ROOT / 'wide_transfer/clock-pressure-transfer-external-verification.json'
REGISTRATION = 'e25df03851e518d500aaa3a75c013405a9c7ee0edd83b6baf1259badf1396cd0'
REPORT_DIGEST = '2cd0816ef60457b739addf70dbf91efbfc020b19a5cec5f3fc0fe1685fa27d1f'
DESIGNS = {**development.FAMILIES, current.REFUSAL: current}
CASES = tuple((family, law, draw) for family, design in DESIGNS.items() for law in design.regimes(family)
              for draw in (2272900, 2272901))
EXPLICIT = {'WIDE_TRANSFER_MATCHED_PRESSURE_TRANSFER_FREEZE.md',
            '.github/workflows/wide-transfer-matched-pressure-transfer-freeze.yml',
            REPORT.relative_to(ROOT).as_posix(), REPLAYS.relative_to(ROOT).as_posix()}


def reproduce(identity):
    family, law, draw = identity
    result = study.compare(DESIGNS[family], identity, 'disclosed-matched-pressure-readiness')
    raw = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    traces = [result['arms'][arm] for arm in study.ARMS]
    if family == current.REFUSAL:
        if any(trace != dict(refused=True, spent=0) for trace in traces):
            raise ValueError('a readiness refusal must occur before any interaction')
        return dict(family=family, law=law, draw=draw, refused=True, evidence=sha256(raw).hexdigest())
    if any(trace['paid_loss'] or trace['scope_failure'] for trace in traces):
        raise ValueError('the probe comparison must preserve protection in readiness histories')
    first = [trace['sequence_renewals'][0][2] if trace['sequence_renewals'] else None for trace in traces]
    if all(first) and first[0] != first[1]:
        raise ValueError('the two schedules began with different protected modes')
    return dict(family=family, law=law, draw=draw, first_mode=first, evidence=sha256(raw).hexdigest())


def readiness(rows):
    actual = {(row['family'], row['law'], row['draw']) for row in rows}
    if actual != set(CASES) or len(rows) != len(CASES):
        raise ValueError('replay every disclosed readiness history before choosing external families')
    covered = {row['family'] for row in rows if all(row.get('first_mode', (None,)))}
    if not {current.tasks.SAMPLING, current.tasks.ELIMINATION} <= covered:
        raise ValueError('exercise the protected schedule on both disclosed pressure mechanisms')


def predecessor():
    receipt = read_json(REPORT)
    if (current.lock() != REGISTRATION or receipt['registration'] != REGISTRATION
            or receipt['report_sha256'] != REPORT_DIGEST or receipt['matched_draws'] != 30720
            or receipt['shards'] != 240 or receipt['histories'] != 109 or receipt['byte_exact'] != 109):
        raise ValueError('seal the learner only after reproducing the preceding hosted evidence')
    return dict(registration=REGISTRATION, report=REPORT_DIGEST)


def tracked_sources():
    listed = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z']).decode().split('\0')
    return sorted(EXPLICIT | {name for name in listed if name.endswith('.py') or
                             'requirements' in Path(name).name and name.endswith('.txt') or
                             Path(name).name in {'pyproject.toml', 'uv.lock'}})


def manifest(files):
    return dict(preceding=predecessor(), sources={name: file_hash(ROOT / name) for name in files})


def verify():
    expected = read_json(LOCK)
    if not EXPLICIT <= set(expected['sources']) or expected != manifest(expected['sources']):
        raise ValueError('the sealed learner, scope, or evaluation settings changed')
    readiness(read_json(REPLAYS))
    return file_hash(LOCK)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    operation = cli.add_mutually_exclusive_group(required=True)
    operation.add_argument('--prepare-replays', action='store_true')
    operation.add_argument('--seal', action='store_true')
    operation.add_argument('--output', type=Path)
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
            raise ValueError('the hosted learner did not reproduce the sealed disclosed histories')
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=digest, replays=rows))
