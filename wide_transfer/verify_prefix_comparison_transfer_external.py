"""Independently verify the signed protected policy contrasts."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import prefix_comparison_transfer_external as design
from wide_transfer import verify_paired_history_assignment as verification


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with patch.object(verification, 'study', design):
        verification.verify(read_json(args.sources), read_json(args.report), args.output, args.workers)
