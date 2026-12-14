"""Seal the new count learner before selecting its external environments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import public_cue_spin_external as spin
from wide_transfer import public_cue_transfer_external_panel as previous_design
from wide_transfer import public_segment_count_evaluation as study
from wide_transfer import verify_public_cue_transfer as previous
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/public-segment-count-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/public-segment-count-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_SEGMENT_COUNT_FREEZE.md', '.github/workflows/wide-transfer-segment-count-freeze.yml',
    'wide_transfer/public_cue_segment_count_engineering.py', 'wide_transfer/public_segment_count_transfer.py',
    'wide_transfer/public_segment_count_evaluation.py', 'wide_transfer/verify_public_segment_count.py',
    'wide_transfer/public-segment-count-disclosed-replays.json',
    'wide_transfer/public-cue-transfer-learner-lock.json',
    'wide_transfer/public-cue-transfer-qualification-lock.json',
    'wide_transfer/public-cue-spin-external-lock.json',
    'wide_transfer/public_cue_transfer_external_panel.py', 'wide_transfer/public_cue_transfer_external_tasks.py',
    'wide_transfer/public_cue_spin_task.py', 'wide_transfer/public_cue_spin_external.py',
)
DRAW, NAMESPACE = 2056899, 'seal-public-segment-counts'
CASES = (
    *((family, law, DRAW) for family in (previous_design.tasks.TELEGRAPH, previous_design.tasks.QUOTA)
      for law in previous_design.regimes(family)),
    *((previous_design.tasks.VANE, law, DRAW) for law in ('stationary', 'observation', 'aliased')),
    *((spin.NAME, law, DRAW) for law in spin.regimes(spin.NAME)),
    *((previous_design.REFUSAL, law, DRAW) for law in previous_design.regimes(previous_design.REFUSAL)),
)


def replay(identity):
    family, _, _ = identity
    design = spin if family == spin.NAME else previous_design
    record = study.compare(design, identity, namespace=NAMESPACE)
    blob = (json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    outcomes = {}
    for arm, result in record['arms'].items():
        if result.get('refused'):
            outcomes[arm] = result
        else:
            outcomes[arm] = dict(early=result['scores']['early']['gain'], final=result['scores']['final']['gain'],
                                 cumulative=result['cumulative_gain'], alarms=result['alarms'],
                                 attempts=[(row['route'], row['approval'], row['count_archive'], row['count_entry_repeats'])
                                           for row in result['trials']], renewals=len(result['sequence_renewals']))
    return dict(identity=identity, sha256=sha256(blob).hexdigest(), outcomes=outcomes)


def manifest():
    predecessor = previous.verify()
    previous_design.lock()
    spin.lock()
    return dict(predecessor=predecessor, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the count learner, verification histories or scorer changed')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument('--prepare-replays', type=Path)
    outputs.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    digest = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        observed = list(pool.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, observed)
    else:
        if json.loads(json.dumps(observed)) != read_json(REPLAYS):
            raise ValueError('hosted disclosed replays differ from the sealed records')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=digest, replays=observed))


if __name__ == '__main__':
    main()
