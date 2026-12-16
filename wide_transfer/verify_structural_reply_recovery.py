"""Seal structural reply diagnosis and repair after the previous study closes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import completed_window_marker_repair as repair
from wide_transfer import structural_reply_recovery_runner as study
from wide_transfer import variable_commitment_payoff_correction as corrected
from wide_transfer import variable_commitment_transfer_external as preceding
from wide_transfer import verify_variable_commitment_transfer as prior
from wide_transfer.verify import ROOT


BASE = 'structural-reply-recovery'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PRECEDING = ROOT / 'wide_transfer/variable-commitment-transfer-external-verification.json'
REPLICATION = ROOT / 'wide_transfer/variable-commitment-payoff-correction-verification.json'
DRAW = 2260600
WINDOWS = repair.monitor.FAMILIES
FEEDBACK = set(study.delayed.feedback.PANELS)
PRESERVE = (prior.earlier.SPARSE | {prior.CUTTING, repair.monitor.disclosed.tasks.NATIVE,
                                   repair.monitor.disclosed.tasks.STEERING})
REFUSALS = prior.REFUSALS
PANELS = {**prior.PANELS, **dict.fromkeys(repair.monitor.older.NOMINATIONS, repair.monitor.older),
          **study.delayed.feedback.PANELS}
CASES = (*((family, law, DRAW) for family in sorted(PRESERVE | REFUSALS | FEEDBACK | set(WINDOWS))
           for law in PANELS[family].regimes(family)),
         *((prior.CUTTING, 'observation', draw) for draw in range(DRAW + 1, DRAW + 5)))
SOURCES = (
    'WIDE_TRANSFER_STRUCTURAL_REPLY_RECOVERY_FREEZE.md', '.github/workflows/wide-transfer-structural-reply-recovery-freeze.yml',
    'wide_transfer/verify_structural_reply_recovery.py', 'wide_transfer/structural_reply_recovery_runner.py',
    'wide_transfer/completed_window_monitor_development.py', 'wide_transfer/completed_window_marker_repair.py',
    'wide_transfer/completed_window_command_repair.py', 'wide_transfer/delayed_feedback_representation_development.py',
    'wide_transfer/delayed_feedback_live_development.py', PRECEDING.relative_to(ROOT).as_posix(),
    REPLICATION.relative_to(ROOT).as_posix(), REPLAYS.relative_to(ROOT).as_posix(),
)


def reproduce(identity):
    return study.compare(PANELS[identity[0]], identity, namespace='disclosed-structural-reply-readiness')


def readiness(rows):
    checked = {(row['family'], row['law'], row['draw']) for row in rows}
    if checked != set(CASES) or len(rows) != len(CASES):
        raise ValueError('cover every disclosed readiness case exactly once')
    evidence = dict(frame=False, command=False, variable=False, delay=False)
    for row in rows:
        family, law, outcomes = row['family'], row['law'], row['arms']
        if set(outcomes) != set(study.ARMS):
            raise ValueError('reproduce every registered variant on the readiness roster')
        if family in REFUSALS:
            if any(outcome != dict(refused=True, spent=0) for outcome in outcomes.values()):
                raise ValueError('refuse both kinds of inadequate protection before any reset')
            continue
        if any(outcome['paid_loss'] or outcome['scope_failure'] for outcome in outcomes.values()):
            raise ValueError('every outcome requires a protected operating and fitting scope')
        reference = dict(outcomes[study.REFERENCE])
        reference.pop('structural_recovery')
        reference.pop('delayed_feedback')
        for arm in (study.WATCH, study.REPLY, study.PRIMARY):
            outcome = dict(outcomes[arm])
            counts = outcome.pop('structural_recovery')
            delay = outcome.pop('delayed_feedback')
            if family in PRESERVE and law not in ('aliased', 'misdirected') and outcome != reference:
                raise ValueError('the reply monitor displaced a policy on an unmodified proposal route')
            repairs = [trial['route'] for trial in outcome['trials'] if trial['approval']
                       and trial['start'] >= row['switch']]
            evidence['variable'] |= study.previous.live.TAG in repairs
            if arm == study.REPLY and repair.live.TAG in repairs:
                evidence['frame'] |= bool(counts['marker_nominations'])
                evidence['command'] |= bool(counts['permutation_nominations'])
            if arm == study.PRIMARY and study.delayed.TAG in repairs:
                evidence['delay'] |= bool(delay['nominations'])
    if not all(evidence.values()):
        raise ValueError(f'exercise both checked reply repairs, variable commitments and delayed feedback: {evidence}')


def manifest():
    report = read_json(PRECEDING)
    correction = read_json(REPLICATION)
    lock = preceding.lock()
    with patch.object(preceding, 'lock', lambda: lock):
        corrected_lock = corrected.lock()
    if (report['registration'] != lock or report['shards'] != 240 or report['matched_draws'] != 15360
            or report['byte_exact'] != report['histories'] or report['histories'] < 90):
        raise ValueError('authenticate the complete preceding experiment before sealing a successor')
    if (correction['registration'] != corrected_lock or correction['shards'] != 128
            or correction['matched_draws'] != 8192 or correction['byte_exact'] != correction['histories']
            or correction['histories'] < 48):
        raise ValueError('authenticate the corrected-payoff replication before sealing a successor')
    return dict(preceding=lock, corrected=corrected_lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the structural reply recovery learner changed after the seal')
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
                raise ValueError('the hosted seal differs from the disclosed local histories')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=lock, replays=rows))
