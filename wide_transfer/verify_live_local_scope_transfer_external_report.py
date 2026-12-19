"""Reassemble and independently replay the authenticated local-scope transfer run."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import live_checked_representation_replay_audit as audit
from wide_transfer import live_local_scope_transfer_external as design
from wide_transfer import verify_public_history_reuse_external_report as shared


FROZEN_REGISTRATION = design.registration


@contextmanager
def report_registration():
    """Bind the external panel's refusal label in the inherited cell scorer."""
    with FROZEN_REGISTRATION(), patch.object(design.study.disclosed, 'REFUSAL', design.REFUSAL):
        yield


def assemble(source, output):
    with report_registration():
        design.study.harness.assemble(source, output)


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
    with patch.object(audit, 'design', design), patch.object(design, 'registration', report_registration):
        audit.verify(sources, report, output, workers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--sources', type=Path)
    inputs.add_argument('--assemble-source', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.assemble_source:
        if args.report:
            parser.error('--report requires --sources')
        assemble(args.assemble_source, args.output)
    else:
        verify(read_json(args.sources), read_json(args.report) if args.report else None, args.output, args.workers)
