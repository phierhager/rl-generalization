"""Authenticate the adaptive fitting report and independently replay its loss histories."""

from functools import partial
import gzip
import json
from unittest.mock import patch

from wide_transfer import adaptive_terminal_evidence_study as design
from wide_transfer import verify_public_history_reuse_external_report as report


RECOVER = report.recover


def recover(metadata, source, lock, *, partial):
    receipts, plan, statuses = RECOVER(metadata, source, lock, partial=partial)
    known = {line for _, line in plan}
    for file in sorted(source.glob('*.jsonl.gz')):
        with gzip.open(file, 'rb') as stream:
            for line in stream:
                if line in known:
                    continue
                row = json.loads(line)
                loss = any(score['raw_loss'] for trace in row['arms'].values()
                           for score in trace.get('scores', {}).values())
                if loss:
                    plan.append((('assessment_only_loss',), line))
    return receipts, plan, statuses


if __name__ == '__main__':
    conditions = sum(len(design.regimes(family)) for family in design.NOMINATIONS)
    with (patch.object(design, 'study', design, create=True),
          patch.multiple(report, design=design, recover=recover),
          patch.object(report.stage, 'observations', partial(report.stage.observations, conditions=conditions))):
        report.main()
