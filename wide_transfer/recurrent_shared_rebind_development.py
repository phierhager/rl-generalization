"""Let retained transformations and new proposals compete in the same repair screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer.recurrent_rebind_development import ARMS, PANELS, Rebind, evaluate, metered, relabel, service
from wide_transfer.recurrent_rebind_early_development import checkpoints


DRAWS = range(1843320, 1843328)
METHODS = (*ARMS, 'shared_rebind_screen')


class SharedScreen(Rebind):
    def propose(self, world, reference, capability, deadline, seed, floor, score):
        retained = ()
        if self.rules is not None and not self.tried:
            self.tried = True
            retained = relabel(self.rules, capability.allowed_commands, world.interface.fallback)
        return self.base(world, reference, capability, deadline, seed, floor, score, retained=retained)


def run(native, reference, seed, floor, score, arm, **kwargs):
    if arm != METHODS[-1]:
        return metered(native, reference, seed, floor, score, arm, **kwargs)
    memory = SharedScreen(service.short_admission, kwargs['build'])
    with patch.object(service, 'short_admission', memory.admit):
        return service.run(native, reference, seed, floor, score, arm, **dict(kwargs, build=memory.propose))


def case(identity):
    _, family, law, draw = identity
    result, evaluation = evaluate(identity, arms=METHODS, runner=run)
    rows = []
    for row in checkpoints(result, evaluation, family, law, draw):
        clock = row['switch']+row['offset']
        history = result['arms'][row['arm']]['receipt']['attempts']
        fitted = [entry for entry in history if entry['finish'] <= clock and 'rebind_selected' in entry['fitted']]
        row['tested_relabeling'] = any(entry['fitted'].get('retained_candidates', entry['fitted'].get('rebind_options', 0))
                                       for entry in fitted)
        row['approved_relabeling'] = any(entry['approved'] and entry['fitted']['rebind_selected'] for entry in fitted)
        rows.append(row)
    return rows


def report(output, workers):
    roster = [(index, family, law, draw) for index, panel in enumerate(PANELS)
              for family, spec in panel.FAMILIES.items() if spec.qualified
              for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for series in pool.map(case, roster, chunksize=2) for row in series]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
