"""Seal complete-program discovery before prospective environment selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import commitment_slot_transfer_runner as study
from wide_transfer import public_commitment_slot_service as live
from wide_transfer.verify import ROOT


BASE = 'commitment-slot-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PRECEDING = ROOT / 'wide_transfer/joint-reply-transfer-external-verification.json'
DRAW = 2248850
PANELS = {**{name: live.preceding for name in live.preceding.NOMINATIONS},
          **{name: live.latest for name in live.latest.NOMINATIONS}, live.latest.REFUSAL: live.latest}
CASES = tuple((family, law, DRAW) for family, panel in PANELS.items() for law in panel.regimes(family))
CONTROLS = (live.preceding.tasks.FAULTS, live.latest.tasks.REPORTS)
SOURCES = ('WIDE_TRANSFER_COMMITMENT_SLOT_FREEZE.md', '.github/workflows/wide-transfer-commitment-slot-freeze.yml',
           'wide_transfer/commitment_slot_transfer_runner.py', 'wide_transfer/public_commitment_slot_service.py',
           'wide_transfer/public_commitment_slot_development.py', 'wide_transfer/verify_commitment_slot_transfer.py',
           PRECEDING.relative_to(ROOT).as_posix(), REPLAYS.relative_to(ROOT).as_posix())


def reproduce(identity):
    return study.compare(PANELS[identity[0]], identity, namespace='disclosed-complete-slot-transfer-readiness')


def readiness(rows):
    keys = {(row['family'], row['law'], row['draw']) for row in rows}
    if keys != set(CASES) or len(rows) != len(CASES):
        raise ValueError('reproduce the registered readiness roster exactly once')
    if any(set(row['arms']) != set(study.ARMS) for row in rows):
        raise ValueError('report all preparation arms')
    protected = [row for row in rows if row['family'] != live.latest.REFUSAL]
    controls = [row for row in rows if row['family'] == live.latest.REFUSAL]
    if any(trace['paid_loss'] or trace['scope_failure'] for row in protected for trace in row['arms'].values()):
        raise ValueError('preserve scope in every protected preparation case')
    if any(not trace.get('refused') or trace['spent'] for row in controls for trace in row['arms'].values()):
        raise ValueError('refuse without adequate protection before any interaction')
    for arm in (study.SHORT, study.PRIMARY):
        approved = {row['family'] for row in protected
                    if any(trial['approval'] and trial['route'] == live.TAG for trial in row['arms'][arm]['trials'])}
        if len(approved) < 2:
            raise ValueError('exercise both complete-program budgets through admission in multiple families')
        for row in protected:
            if row['family'] not in CONTROLS:
                continue
            expected, observed = (dict(row['arms'][name]) for name in (study.REFERENCE, arm))
            expected.pop('complete_slot_replay')
            counts = observed.pop('complete_slot_replay')
            if any(counts.values()) or expected != observed:
                raise ValueError('preserve the previous protected service on negative timing controls')


def manifest():
    signed = read_json(PRECEDING)
    preceding = live.latest.lock()
    if (signed['registration'] != preceding or signed['matched_draws'] != 15360
            or signed['shards'] != 240 or signed['histories'] != signed['byte_exact']):
        raise ValueError('authenticate the preceding external data and registered report')
    return dict(preceding=preceding, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the complete-program learner or its preceding evidence changed')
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
        seal = verify() if args.output else None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(reproduce, CASES))
        readiness(rows)
        if args.prepare_replays:
            write_json(REPLAYS, rows)
        else:
            if json.loads(json.dumps(rows)) != read_json(REPLAYS):
                raise ValueError('the hosted histories differ from the sealed preparation histories')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=seal, replays=rows))
