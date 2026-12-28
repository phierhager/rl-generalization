"""Measure exact planner dispatch equivalence on disclosed engineering histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import batched_history_policy as batch
from wide_transfer import checked_completion_evaluation as study
from wide_transfer import checked_completion_external as panel
from wide_transfer import escalated_evidence_external as previous


CASES = (
    *((panel.__name__, panel.tasks.CHAMBER, law, study.ENGINEERING)
      for law in ('stationary', 'dynamics', 'observation', 'actions')),
    *((previous.__name__, previous.tasks.BACKLASH, law, study.ENGINEERING)
      for law in ('stationary', 'dynamics')),
)


def measured(design, identity):
    start = perf_counter()
    row = study.evaluate_case(design, identity)
    elapsed = perf_counter() - start
    blob = (json.dumps(row, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    return sha256(blob).hexdigest(), elapsed


def compare(case):
    design, *identity = case
    old_hash, old_seconds = measured(design, tuple(identity))
    with patch.object(study.cache, 'CachedHistoryPolicy', batch.BatchedHistoryPolicy):
        new_hash, new_seconds = measured(design, tuple(identity))
    family, law, draw = identity
    if old_hash != new_hash:
        raise ValueError(f'planned history diverged at {family}:{law}:{draw}')
    return dict(family=family, law=law, draw=draw, cached_seconds=old_seconds, batched_seconds=new_seconds,
                sha256=old_hash)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(compare, CASES))
    write_csv(args.output, results)
