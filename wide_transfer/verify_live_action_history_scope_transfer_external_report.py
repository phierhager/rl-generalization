"""Independently authenticate and replay the frozen live action-history transfer experiment."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import live_checked_representation_replay_audit as audit
from wide_transfer import live_action_history_scope_transfer_external as design
from wide_transfer import verify_live_local_scope_transfer_external_report as earlier


def verify(sources, report, output, workers):
    with patch.object(earlier, 'design', design):
        earlier.verify_engineering(sources)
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
