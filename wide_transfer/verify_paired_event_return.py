"""Reproduce the signed matched evidence, report, and selected histories."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import paired_event_return_study as study
from wide_transfer import verify_paired_history_assignment as authentication


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources', type=Path, required=True)
    cli.add_argument('--report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=3)
    args = cli.parse_args()
    with patch.object(authentication, 'study', study):
        authentication.verify(read_json(args.sources), read_json(args.report), args.output, args.workers)
