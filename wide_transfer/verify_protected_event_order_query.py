"""Authenticate and reproduce every draw in the event-order query comparison."""

import argparse
from pathlib import Path

from confirmatory.study import read_json
from wide_transfer import protected_event_order_query_report as design
from wide_transfer.verify_observation_latent_excitation_report import verify


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources', type=Path, required=True)
    cli.add_argument('--report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    verify(read_json(args.sources), read_json(args.report), args.output, args.workers, design=design,
           roster=design.study.roster, evaluate=design.study.compare)
