"""Seal the variable-count portfolio after independently verifying completed-window transfer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import completed_window_transfer_external as preceding
from wide_transfer import variable_commitment_transfer_runner as study
from wide_transfer import verify_completed_window_transfer as earlier
from wide_transfer.verify import ROOT


BASE = 'variable-commitment-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PRECEDING = ROOT / 'wide_transfer/completed-window-transfer-external-verification.json'
DRAW = 2259800
PANELS = {**earlier.PANELS, **dict.fromkeys((*preceding.NOMINATIONS, preceding.REFUSAL), preceding)}
TASKS = (*earlier.TARGETS, *preceding.NOMINATIONS, preceding.REFUSAL)
CUTTING = study.live.variable.cutting_panel.tasks.CUTTING
CASES = (*((family, law, DRAW) for family in TASKS for law in PANELS[family].regimes(family)),
         *((CUTTING, 'observation', draw) for draw in (2259801, 2259802)))
REFUSALS = {preceding.REFUSAL, study.live.variable.events_panel.REFUSAL}
PRESERVATION = {*earlier.SPARSE, preceding.tasks.INSPECTION, preceding.tasks.TRIMMING}
SOURCES = (
    'WIDE_TRANSFER_VARIABLE_COMMITMENT_TRANSFER_FREEZE.md', '.github/workflows/wide-transfer-variable-commitment-transfer-freeze.yml',
    'wide_transfer/verify_variable_commitment_transfer.py', 'wide_transfer/variable_commitment_transfer_runner.py',
    'wide_transfer/variable_length_program_service_development.py', 'wide_transfer/variable_length_program_development.py',
    'wide_transfer/variable_program_quotient_repair.py', 'wide_transfer/variable_program_codec_repair.py',
    PRECEDING.relative_to(ROOT).as_posix(), REPLAYS.relative_to(ROOT).as_posix(),
)


def reproduce(identity):
    return study.compare(PANELS[identity[0]], identity, namespace='disclosed-variable-commitment-readiness')


def readiness(rows):
    identities = {(row['family'], row['law'], row['draw']) for row in rows}
    if identities != set(CASES) or len(rows) != len(CASES):
        raise ValueError('the disclosed roster must contain each case exactly once')
    categories = dict(variable=False, rebound=False, windows=False)
    for row in rows:
        family, law = row['family'], row['law']
        histories = row['arms']
        if set(histories) != set(study.ARMS):
            raise ValueError('keep every comparison arm on the readiness roster')
        if family in REFUSALS:
            if any(trace != dict(refused=True, spent=0) for trace in histories.values()):
                raise ValueError('insufficient protection requires refusal before spending')
            continue
        if any(trace['paid_loss'] or trace['scope_failure'] for trace in histories.values()):
            raise ValueError('the new portfolio must preserve protected scope')
        control = dict(histories[study.REFERENCE])
        control.pop('variable_commitments')
        for arm in (study.FRESH, study.PRIMARY):
            trace = dict(histories[arm])
            counts = trace.pop('variable_commitments')
            allowed = {trial['route'] for trial in trace['trials'] if trial['approval']}
            if family in PRESERVATION and law not in ('aliased', 'misdirected') and trace != control:
                raise ValueError('the new fallback displaced a previously successful window or constant-count route')
            categories['variable'] |= study.live.TAG in allowed
            categories['rebound'] |= bool(study.live.TAG in allowed and counts.get('rebinds'))
            categories['windows'] |= study.live.portfolio.timing.TAG in allowed
    if not all(categories.values()):
        raise ValueError(f'exercise both kinds of protected proposal and archive repair: {categories}')


def manifest():
    proof = read_json(PRECEDING)
    lock = preceding.lock()
    if (proof['registration'] != lock or proof['shards'] != 240 or proof['matched_draws'] != 15360
            or proof['histories'] < 90 or proof['byte_exact'] != proof['histories']):
        raise ValueError('close the preceding external study before a new freeze')
    return dict(preceding=lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the variable-count portfolio or its registration evidence changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    command = cli.add_mutually_exclusive_group(required=True)
    command.add_argument('--prepare-replays', action='store_true')
    command.add_argument('--seal', action='store_true')
    command.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        readiness(read_json(REPLAYS))
        write_json(LOCK, manifest())
    else:
        lock = verify() if args.output else None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(reproduce, CASES))
        readiness(rows)
        if args.prepare_replays:
            write_json(REPLAYS, rows)
        else:
            if json.loads(json.dumps(rows)) != read_json(REPLAYS):
                raise ValueError('the hosted computation differed from the sealed preparation histories')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=lock, replays=rows))
