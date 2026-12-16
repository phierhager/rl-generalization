"""Reproduce the independent feedback and gain attribution from verified source payloads."""

import argparse
from pathlib import Path

from wide_transfer import recurrent_feedback_transfer_panel as registry
from wide_transfer.recurrent_context_transfer_diagnostics import signed_records, summarize
from wide_transfer.recurrent_feedback_transfer_evaluation import ARMS, validate


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    records = signed_records(args.source, registry=registry, validator=validate)
    summarize(records, args.output, registry=registry, arms=ARMS)
