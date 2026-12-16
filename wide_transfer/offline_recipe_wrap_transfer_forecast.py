"""Forecast the sensor-wrap evidence available to the frozen recipe scout."""

import argparse
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.live_additive_recipe_external_tasks import BALANCE, FILTER, TASKS
from wide_transfer.offline_recipe_wrap_identification import coverage, evidence_in_lot


def forecast():
    for family in (FILTER, BALANCE):
        task = TASKS[family]
        outcomes = evidence_in_lot(task.strokes, task.precision, task.additive, task.modulus, task.scale, task.offset)
        for row in coverage(outcomes, task.surfaces, 4):
            yield dict(family=family, law='observation', **row)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    options = cli.parse_args()
    write_csv(options.output, list(forecast()))
