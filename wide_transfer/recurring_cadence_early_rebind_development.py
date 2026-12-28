"""Test archive-quality commitments before screening every complete map."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_recurring_cadence_service as service


cadence = service.cadence
BASE_SEARCH = cadence.choose


def choose(trials, reference, frame, commands, seed, *, fit=cadence.FIT, check=cadence.CHECK, minimum=0.):
    if minimum <= 0. or frame is None:
        return BASE_SEARCH(trials, reference, frame, commands, seed, fit=fit, check=check, minimum=minimum)
    tables = list(permutations(commands))
    Random(f'{seed}:early-cadence-rebind').shuffle(tables)
    for table in tables:
        if trials.available() < fit + check:
            return ()
        actor = cadence.evidence.DeadlineController(cadence.Cadence(reference, frame, table))
        first = trials.gather(actor, fit, 'cadence_early_map_screen')
        if len(first) != fit:
            return ()
        if all(value > trials.floor + minimum for _, value in first):
            validation = trials.gather(actor, check, 'cadence_early_map_check')
            if len(validation) != check:
                return ()
            if mean(value for _, value in validation) > trials.floor + minimum:
                return cadence.rules_for(frame, table)
    return BASE_SEARCH(trials, reference, frame, commands, seed, fit=fit, check=check, minimum=minimum)


def compare(identity):
    rows = []
    for arm, search in (('screen_all_maps', BASE_SEARCH), ('priority_map_checks', choose)):
        with patch.object(cadence, 'choose', search):
            result = service.evaluate(cadence.design, identity, recurring=True)
        rows.append(service.window.previous.summarize(identity, arm, result))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product((cadence.FAMILY,), cadence.design.regimes(cadence.FAMILY),
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
