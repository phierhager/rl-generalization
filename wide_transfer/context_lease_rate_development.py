"""Reweight the frozen context learner's role-blind lease outcomes."""

import argparse
from itertools import product
from math import isclose
from pathlib import Path

from confirmatory.study import read_csv, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_repair import ARMS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.predictable_roles import bound
from wide_transfer.study import ALPHA_HARM
from wide_transfer.triggered_audit_transfer import PHASES


LEVELS = tuple(i / 100 for i in range(5, 96, 5))
KEYS = ('family', 'regime', 'phase')


def loss_paths(cell, initial, repaired):
    pre = int(cell['raw_initial_lease'])
    post = int(cell['raw_repaired_lease'])
    union = int(cell['raw_any'])
    both = pre + post - union
    none = int(cell['draws']) - union
    if min(both, none, pre - both, post - both) < 0:
        raise ValueError('one policy lease contributes at most one raw loss')
    return [()] * none + [(initial,)] * (pre - both) + [(repaired,)] * (post - both) + [(initial, repaired)] * both


def report(losses, official, output):
    loss_cells = {tuple(row[k] for k in KEYS): row for row in read_csv(losses) if row['arm'] == ARMS[-1]}
    official_cells = {tuple(row[k] for k in KEYS): row for row in read_csv(official)
                      if row['qualified'] == 'True' and row['arm'] == ARMS[-1]}
    if loss_cells.keys() != official_cells.keys():
        raise ValueError('the assignment comparison requires all registered laws at both clocks')
    tail = ALPHA_HARM / (7 * len(ARMS) * len(PHASES) * design.PANEL.qualifying)
    grid_tail = tail / (2 * len(LEVELS))
    rows = []
    for family, law, phase in sorted(loss_cells):
        cell = loss_cells[family, law, phase]
        actual = official_cells[family, law, phase]
        sample = int(cell['draws'])
        first_gain, repaired_gain = (float(cell[key] or '0') / (OPERATIONAL * sample)
                                     for key in ('initial_gain_total', 'repaired_gain_total'))
        realized = bound(loss_paths(cell, OPERATIONAL, OPERATIONAL), OPERATIONAL, 2, tail)
        realized_gain = (first_gain + repaired_gain) * OPERATIONAL
        oracle_share = float(actual['offered_gain']) / (float(actual['ceiling']) - float(actual['reference']))
        if not (isclose(realized.upper, float(actual['integrated_upper']), abs_tol=1e-12)
                and isclose(realized_gain, oracle_share, abs_tol=1e-12)):
            raise ValueError('the role-blind accounting must reproduce the original score')
        for method, rate in product(('constant', 'after_repair'), LEVELS):
            initial = rate if method == 'constant' else OPERATIONAL
            paths = loss_paths(cell, initial, rate)
            forecast = bound(paths, max(initial, rate), 2, grid_tail)
            rows.append(dict(family=family, law=law, phase=phase, assignment=method, rate=rate,
                             cumulative_point_harm=forecast.mean, cumulative_harm_upper=forecast.upper,
                             oracle_gain_share=initial * first_gain + rate * repaired_gain))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--losses', required=True, type=Path)
    parser.add_argument('--official', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    report(**vars(parser.parse_args()))
