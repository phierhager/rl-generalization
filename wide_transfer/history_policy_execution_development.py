"""Compare cached and original execution on the reserved backlash histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import cached_history_policy, history_conditioned_control
from wide_transfer import escalated_evidence_evaluation as study
from wide_transfer import escalated_evidence_external as design


def measured(identity):
    started = perf_counter()
    outcome = study.evaluate_case(design.__name__, identity)
    seconds = perf_counter() - started
    encoded = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    return sha256(encoded).hexdigest(), seconds


def compare(law):
    identity = design.tasks.BACKLASH, law, study.ENGINEERING
    reference, before = measured(identity)
    with patch.object(history_conditioned_control, 'Policy', cached_history_policy.CachedHistoryPolicy):
        cached, after = measured(identity)
    if reference != cached:
        raise ValueError(f'cached execution changed the reserved outcome in {law}')
    return dict(law=law, draw=identity[2], original_seconds=before, cached_seconds=after, sha256=cached)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design.lock()
    laws = design.regimes(design.tasks.BACKLASH)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, list(workers.map(compare, laws)))
