"""Authenticate the combined evidence learner before choosing external assessment tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import escalated_evidence_evaluation as study
from wide_transfer import verify_reply_composition as predecessor
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/escalated-evidence-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/escalated-evidence-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_ESCALATED_EVIDENCE_FREEZE.md', '.github/workflows/wide-transfer-escalated-evidence-freeze.yml',
    'wide_transfer/verify_escalated_evidence.py', 'wide_transfer/escalated_evidence_evaluation.py',
    'wide_transfer/checked_motion_reply_service.py', 'wide_transfer/motion_chart_transport_service.py',
    'wide_transfer/control_history_chart.py', 'wide_transfer/control_history_chart_development.py',
    'wide_transfer/history_reachable_capture.py', 'wide_transfer/motion_chart_alignment.py',
    'wide_transfer/motion_chart_goal.py', 'wide_transfer/reachable_capture.py',
    'wide_transfer/escalated-evidence-disclosed-replays.json', 'wide_transfer/reply-composition-learner-lock.json',
    'wide_transfer/reply-composition-external-lock.json',
)
DRAW, NAMESPACE = 2102900, 'seal-escalated-motion-evidence'
CASES = tuple((family, law, DRAW) for family, law, _ in predecessor.CASES)


def replay(identity):
    outcome = study.compare(predecessor.Disclosed, identity, namespace=NAMESPACE)
    data = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    details = {}
    for name, row in outcome['arms'].items():
        if row.get('refused'):
            if row['spent'] != 0:
                raise ValueError('a refusal consumed interactions')
            details[name] = row
            continue
        if row['scope_failure'] or row['paid_loss']:
            raise ValueError(f'a protected source replay changed scope or paid below retreat at {identity}/{name}')
        details[name] = dict(early=row['scores']['early']['gain'], final=row['scores']['final']['gain'],
                             raw=row['any_raw_loss'], paid=row['paid_loss'], scope=row['scope_failure'],
                             episodes=[(trial['route'], trial['approval'], trial['serialized_approval'], trial['reused'],
                                        trial['short_motion_check'], trial['extended_motion'],
                                        trial['short_motion_approval']) for trial in row['trials']])
    return dict(identity=identity, sha256=sha256(data).hexdigest(), outcomes=details)


def manifest():
    return dict(predecessor=predecessor.verify(), files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the combined learner, evaluator or disclosed evidence changed after sealing')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-replays', type=Path)
    mode.add_argument('--output', type=Path)
    args = parser.parse_args()
    signature = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=2) as workers:
        rows = list(workers.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, rows)
    else:
        if json.loads(json.dumps(rows)) != read_json(REPLAYS):
            raise ValueError('hosted source replays differ from the sealed local source')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=rows))


if __name__ == '__main__':
    main()
