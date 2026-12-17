"""Reassemble and independently replay the authenticated local-scope transfer run."""

import argparse
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import live_checked_representation_replay_audit as audit
from wide_transfer import live_local_scope_transfer_external as design
from wide_transfer import verify_public_history_reuse_external_report as shared


def verify_engineering(sources):
    name = f'{design.BASE}-engineering'
    if name not in sources:
        return
    lock = design.lock()
    roster = design.matrix(1)
    fixtures = read_json(design.FIXTURE)
    members = [member for job in roster for member in shared.authentication.names(job['task'], job['law'], 0)]
    archive = shared.authentication.authenticated_members(sources[name], members)
    with patch.object(shared, 'design', design):
        for job in roster:
            _, (record,) = shared.source_lines(archive, job, lock, engineering=True)
            key = f"{job['task']}:{job['law']}"
            if sha256(record.rstrip(b'\n')).hexdigest() != fixtures[key]:
                raise ValueError(f'the authenticated engineering history differs from the sealed fixture for {key}')


def verify(sources, report, output, workers):
    verify_engineering(sources)
    with patch.object(audit, 'design', design):
        audit.verify(sources, report, output, workers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    verify(read_json(args.sources), read_json(args.report) if args.report else None, args.output, args.workers)
