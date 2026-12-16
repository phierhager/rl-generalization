"""Authenticate the live completion portfolio before choosing external families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import checked_completion_development_study as development
from wide_transfer import checked_completion_evaluation as study
from wide_transfer import escalated_evidence_external as disclosed
from wide_transfer import reply_composition_external as split
from wide_transfer import verify_escalated_evidence as predecessor
from wide_transfer import verify_reply_composition as older
from wide_transfer.verify import ROOT


BASENAME = 'checked-completion-live'
LOCK = ROOT / f'wide_transfer/{BASENAME}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASENAME}-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_CHECKED_COMPLETION_LIVE_FREEZE.md', '.github/workflows/wide-transfer-checked-completion-live-freeze.yml',
    'wide_transfer/verify_checked_completion.py', 'wide_transfer/checked_completion_evaluation.py',
    'wide_transfer/checked_completion_service.py', 'wide_transfer/live_checked_completion.py',
    'wide_transfer/cached_history_policy.py', 'wide_transfer/checked-completion-live-disclosed-replays.json',
    'wide_transfer/escalated-evidence-learner-lock.json', 'wide_transfer/escalated-evidence-external-lock.json',
    'wide_transfer/checked-completion-development-lock.json', 'wide_transfer/checked-completion-development-panel-verdict.json',
)
DRAW, NAMESPACE = 2194900, 'seal-live-checked-completion'
NEW_DISCLOSURES = {split.tasks.TRIANGLE: split, **dict.fromkeys(disclosed.NOMINATIONS, disclosed)}
CASES = (
    *((family, law, DRAW) for family, law, _ in predecessor.CASES),
    *((family, law, DRAW) for family, design in NEW_DISCLOSURES.items() for law in design.regimes(family)),
)


class Disclosed(older.Disclosed):
    FAMILIES = {**older.Disclosed.FAMILIES, **{family: design.FAMILIES[family] for family, design in NEW_DISCLOSURES.items()}}

    @classmethod
    def Episodes(cls, family, law, switch, seed):
        design = NEW_DISCLOSURES.get(family)
        return design.Episodes(family, law, switch, seed) if design else super().Episodes(family, law, switch, seed)

    @classmethod
    def ceiling(cls, family, law):
        design = NEW_DISCLOSURES.get(family)
        return design.ceiling(family, law) if design else super().ceiling(family, law)


def replay(identity):
    outcome = study.compare(Disclosed, identity, namespace=NAMESPACE)
    data = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    details = {}
    for arm, row in outcome['arms'].items():
        if row.get('refused'):
            if row['spent'] != 0:
                raise ValueError(f'protected refusal consumed interactions in {identity}')
            details[arm] = row
            continue
        if row['scope_failure'] or row['paid_loss']:
            raise ValueError(f'protected release contract failed at {identity}/{arm}')
        details[arm] = dict(early=row['scores']['early']['gain'], final=row['scores']['final']['gain'],
                            raw=row['any_raw_loss'], paid=row['paid_loss'], scope=row['scope_failure'],
                            structure=[(trial['route'], trial['completion_status'], trial['completion_approval'],
                                        trial['completion_retained']) for trial in row['trials']])
    return dict(identity=identity, sha256=sha256(data).hexdigest(), outcomes=details)


def manifest():
    return dict(predecessor=predecessor.verify(), development=development.lock(),
                files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the live completion portfolio changed after its source freeze')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare-replays', type=Path)
    modes.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    signature = verify() if args.output else None
    if len(CASES) != 86 or len(set(CASES)) != len(CASES):
        raise ValueError('the 86 disclosed replay identities must be unique')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, results)
    else:
        if json.loads(json.dumps(results)) != read_json(REPLAYS):
            raise ValueError('hosted completion histories differ from the source lock')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=results))


if __name__ == '__main__':
    main()
