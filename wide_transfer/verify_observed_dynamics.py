"""Authenticate shared motion and reply learning before external task selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import observed_dynamics_development as disclosed
from wide_transfer import observed_dynamics_evaluation as study
from wide_transfer import shared_program_external as catalogued
from wide_transfer import verify_event_motion as predecessor
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/observed-dynamics-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/observed-dynamics-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_OBSERVED_DYNAMICS_FREEZE.md', '.github/workflows/wide-transfer-observed-dynamics-freeze.yml',
    'wide_transfer/observed_dynamics_service.py', 'wide_transfer/observed_dynamics_evaluation.py',
    'wide_transfer/observed_dynamics_development.py', 'wide_transfer/verify_observed_dynamics.py',
    'wide_transfer/observed-dynamics-disclosed-replays.json', 'wide_transfer/event-motion-learner-lock.json',
    'wide_transfer/event-motion-external-lock.json', 'wide_transfer/event_motion_evidence_budget.py',
    'wide_transfer/checked_overlap_service.py', 'wide_transfer/checked_overlap_development.py',
    'wide_transfer/checked_overlap_evidence_budget.py', 'wide_transfer/checked_overlap_rebinding_development.py',
    'wide_transfer/aliased_overlap_development.py', 'wide_transfer/command_pair_pressure_development.py',
)
DRAW, NAMESPACE = 2098980, 'seal-observed-dynamics'
CASES = (
    *((family, law, DRAW) for family in disclosed.FAMILIES for law in disclosed.LAWS),
    *((catalogued.REFUSAL, law, DRAW) for law in OUTSIDE),
)


class Disclosed:
    REFUSAL = catalogued.REFUSAL
    MOTION = disclosed.motion.Layout(True)
    FAMILIES = {
        **MOTION.families,
        catalogued.REFUSAL: catalogued.FAMILIES[catalogued.REFUSAL],
        disclosed.NAMED: catalogued.FAMILIES[disclosed.NAMED],
        disclosed.ANONYMOUS: catalogued.FAMILIES[disclosed.NAMED],
    }
    reference = staticmethod(catalogued.reference)

    @classmethod
    def Episodes(cls, family, law, switch, seed):
        if family in cls.MOTION.families:
            return cls.MOTION.Episodes(family, law, switch, seed)
        if family == disclosed.ANONYMOUS:
            return disclosed.anonymous.Layout.Episodes(disclosed.NAMED, law, switch, seed)
        return catalogued.Episodes(family, law, switch, seed)

    @classmethod
    def ceiling(cls, family, law):
        if family in cls.MOTION.families:
            return cls.MOTION.ceiling(family, law)
        return catalogued.ceiling(disclosed.NAMED if family == disclosed.ANONYMOUS else family, law)


def replay(identity):
    outcome = study.compare(Disclosed, identity, namespace=NAMESPACE)
    data = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    evidence = {}
    for arm, row in outcome['arms'].items():
        if row.get('refused'):
            evidence[arm] = row
            continue
        evidence[arm] = dict(early=row['scores']['early']['gain'], final=row['scores']['final']['gain'],
                             alarms=row['alarms'], exposed=row['exposed'], raw=row['any_raw_loss'],
                             paid=row['paid_loss'], scope=row['scope_failure'],
                             trials=[(trial['route'], trial['approval'], trial['reused'],
                                      trial['repair_challenges'], trial['failed_repair_challenge'])
                                     for trial in row['trials']])
    return dict(identity=identity, sha256=sha256(data).hexdigest(), outcomes=evidence)


def manifest():
    base = predecessor.verify()
    return dict(predecessor=base, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the checked reply learner, scorer or disclosed evidence changed after sealing')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-replays', type=Path)
    mode.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    signature = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, results)
    else:
        if json.loads(json.dumps(results)) != read_json(REPLAYS):
            raise ValueError('hosted source replays differ from the sealed local records')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=results))


if __name__ == '__main__':
    main()
