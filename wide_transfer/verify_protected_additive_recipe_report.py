"""Authenticate the protected recipe report and independently reproduce each draw."""

import argparse
from pathlib import Path

from confirmatory.study import read_json
from wide_transfer import protected_additive_recipe_report as design
from wide_transfer.verify_observation_latent_excitation_report import verify


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources', type=Path, required=True)
    cli.add_argument('--report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    options = cli.parse_args()
    verify(read_json(options.sources), read_json(options.report), options.output, options.workers, design=design,
           roster=design.study.roster, evaluate=design.study.compare)
