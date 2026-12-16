"""Seal the protected excitation learner before selecting external tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import protected_excitation_transfer_runner as study
from wide_transfer import structural_reply_recovery_external as previous
from wide_transfer.verify import ROOT


BASE = 'protected-excitation'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PREVIOUS = ROOT / 'wide_transfer/structural-reply-recovery-external-verification.json'
CASES = tuple((family, law, draw) for family, panel in sorted(study.proposals.PANELS.items())
              for law in panel.regimes(family) for draw in (2265300, 2265301))
SOURCES = (
    'WIDE_TRANSFER_PROTECTED_EXCITATION_FREEZE.md',
    '.github/workflows/wide-transfer-protected-excitation-freeze.yml',
    'wide_transfer/verify_protected_excitation.py',
    'wide_transfer/protected_excitation_transfer_runner.py',
    'wide_transfer/protected_delay_admission_development.py',
    'wide_transfer/delayed_feedback_excitation_development.py',
    'wide_transfer/delayed_feedback_goal_trials_development.py',
    'wide_transfer/delayed_feedback_graph_repair_development.py',
    'wide_transfer/delayed_reward_contrast_development.py',
    'wide_transfer/delayed_reward_contrast_live_development.py',
    PREVIOUS.relative_to(ROOT).as_posix(),
    REPLAYS.relative_to(ROOT).as_posix(),
)


def reproduce(identity):
    panel = study.proposals.PANELS[identity[0]]
    return study.compare(panel, identity, namespace='disclosed-protected-excitation-readiness')


def readiness(rows):
    identities = {(row['family'], row['law'], row['draw']) for row in rows}
    if identities != set(CASES) or len(rows) != len(CASES):
        raise ValueError('cover the complete disclosed readiness roster')
    induction, contrasts, controls = False, False, {previous.tasks.OPTICS, previous.tasks.VORTEX}
    for row in rows:
        family, arms = row['family'], row['arms']
        if set(arms) != set(study.ARMS):
            raise ValueError('ensure every frozen arm is exercised')
        if family == previous.REFUSAL:
            if any(outcome != dict(refused=True, spent=0) for outcome in arms.values()):
                raise ValueError('decline unverified protection before interacting')
            continue
        if any(outcome['scope_failure'] or outcome['paid_loss'] for outcome in arms.values()):
            raise ValueError('maintain verified protection in ablations and repairs')
        traces = {arm: dict(outcome) for arm, outcome in arms.items()}
        evidence = {arm: outcome.pop('protected_excitation') for arm, outcome in traces.items()}
        if family in controls and any(outcome != traces[study.REFERENCE] for outcome in traces.values()):
            raise ValueError('preserve the disclosed reply routes without a delayed proposal')
        if family == previous.tasks.CATALYST and row['law'] in ('stationary', 'dynamics', 'objective', 'observation', 'actions'):
            induction |= bool(evidence[study.PRIMARY]['supported'] and evidence[study.PRIMARY]['nominations'])
            contrasts |= bool(evidence[study.DIRECTIONAL]['nominations'] and evidence[study.UNIFORM]['delay_checks'])
    if not (induction and contrasts):
        raise ValueError('test both intervention and matched-budget return fitting on disclosed catalyst worlds')


def manifest():
    preceding = read_json(PREVIOUS)
    previous_lock = previous.lock()
    if (preceding['registration'] != previous_lock or preceding['shards'] != 240
            or preceding['matched_draws'] != 15360 or preceding['histories'] != preceding['byte_exact']
            or preceding['histories'] < 90):
        raise ValueError('authenticate the preceding registered report and replays before sealing')
    return dict(preceding=previous_lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the protected excitation learner or thresholds changed after the seal')
    return file_hash(LOCK)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    inputs = cli.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--prepare-replays', action='store_true')
    inputs.add_argument('--seal', action='store_true')
    inputs.add_argument('--output', type=Path)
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
                raise ValueError('the hosted learner differed from disclosed readiness histories')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=lock, replays=rows))
