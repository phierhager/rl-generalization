"""Compare the simple-policy screen with reference resets at the same fitting stage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import simple_policy_screen_development as simple


BASE_SCREEN = simple.screen
NAMESPACE = 'disclosed-charge-matched-simple-policy-screen'


def matched_screen(trials, reference, cap, archived_command, *, placebo, costs):
    commands = tuple(command for command in cap.allowed_commands if command != reference.fallback)
    boundary = simple.service.learner.prior.boundary
    reserve = boundary.PASSIVE + boundary.RANDOM + 12
    planned = len(commands) * simple.SCREEN + simple.CHECK
    if trials.available() < planned + reserve:
        return ()
    start, first = trials.world.spent, len(trials.receipts)
    proposed = () if placebo else BASE_SCREEN(trials, reference, cap, archived_command)
    used = len(trials.receipts) - first
    if trials.clean:
        trials.gather(simple.DeadlineController(reference), planned - used, 'reference_at_constant_screen')
    costs['screen_trials'] += len(trials.receipts) - first
    costs['screen_charge'] += trials.world.spent - start
    return proposed if trials.clean else ()


def compare(identity):
    rows = []
    for arm, enable, placebo in (('frozen_structure', False, False), ('matched_reference_resets', True, True),
                                  ('matched_constant_screen', True, False)):
        costs = dict(screen_trials=0, screen_charge=0)
        with patch.object(simple, 'screen', partial(matched_screen, placebo=placebo, costs=costs)):
            result = simple.evaluate(identity, enable=enable, namespace=NAMESPACE)
        rows.append(dict(simple.summarize(identity, arm, result), **costs))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    disclosed = simple.disclosed
    cohort = product((disclosed.STORAGE, disclosed.RANK), disclosed.preceding.regimes(disclosed.STORAGE),
                     range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cohort) for row in group])
