"""Reassemble the signed transition-pressure study and independently replay incidents."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import live_numeric_transition_pressure_external as design
from wide_transfer import verify_live_event_order_external_report as audit


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources', type=Path, required=True)
    cli.add_argument('--report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with patch.object(audit, 'design', design):
        audit.verify(read_json(args.sources), read_json(args.report), args.output, args.workers)
