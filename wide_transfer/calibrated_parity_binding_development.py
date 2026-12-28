"""Learn a protected commitment table from contextual terminal rewards."""

import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.calibrated_parity_information import task


PREFIXES = 16, 32, 64, 128
LOCAL, FULL, RELEVANT, SELECTED = ARMS = 'local_reports', 'reset_and_all_reports', 'reset_and_relevant_reports', 'selected_fields'
FIELDS = {LOCAL: (1, 2, 3), FULL: (0, 1, 2, 3), RELEVANT: (0, 2, 3)}
LAYOUTS = tuple(mask for width in range(1, 5) for mask in combinations(range(4), width))
REGIMES = 'stationary', 'objective', 'dynamics'
RIDGE = 1.


def expected(hidden, alternate):
    start, left, middle, right = np.moveaxis(hidden, -1, 0)
    parity = left ^ right
    return np.where(parity == (middle ^ start), 2, parity ^ alternate)


def observed(hidden, altered):
    start, left, middle, right = np.moveaxis(hidden, -1, 0)
    return np.stack((start, left, middle ^ altered, left ^ middle ^ right), axis=-1)


def assignments(draw, altered, alternate):
    rng = np.random.default_rng(draw)
    local = rng.integers(0, 2, (max(PREFIXES), task.rounds, 4))
    local[..., 0] = local[:, :1, 0]
    choice = rng.integers(0, 3, local.shape[:-1])
    correct = choice == expected(local, alternate)
    reward = .8 * correct.mean(axis=1) + .2 * correct.all(axis=1)
    return observed(local, altered), choice, reward


def indices(histories, fields):
    return histories[..., fields] @ (2 ** np.arange(len(fields), dtype=np.intp))


def design(histories, commands, fields):
    context = indices(histories, fields)
    armed = np.eye(3)[commands][..., :2] - 1 / 3
    reached = np.eye(2**len(fields))[context]
    interactions = reached[..., None] * armed[..., None, :]
    return interactions.sum(axis=1).reshape(len(histories), -1)


def regress(x, y):
    x_centered = x - x.mean(axis=0)
    center = y.mean()
    coef = np.linalg.solve(x_centered.T @ x_centered + RIDGE * np.eye(x.shape[1]), x_centered.T @ (y - center))
    return coef, center-float(x.mean(axis=0) @ coef)


def nominate(x, y):
    contrasts, _ = regress(x, y)
    return np.column_stack((contrasts.reshape(-1, 2), np.zeros(len(contrasts)//2))).argmax(axis=1)


def fit(histories, actions, payoffs):
    representations = {layout: design(histories, actions, layout) for layout in LAYOUTS}
    errors = []
    for keys, x in representations.items():
        squared = []
        for fold in (0, 1):
            coef, intercept = regress(x[fold::2], payoffs[fold::2])
            delta = x[1-fold::2] @ coef + intercept - payoffs[1-fold::2]
            squared.extend(delta**2)
        errors.append((mean(squared), len(keys), keys))
    _, _, selection = min(errors)
    layouts = dict(FIELDS, **{SELECTED: selection})
    return {arm: (fields, nominate(representations[fields], payoffs)) for arm, fields in layouts.items()}


def measure(fields, decisions, altered, alternate):
    hidden = np.asarray(tuple(product((0, 1), repeat=4)))
    correct = decisions[indices(observed(hidden, altered), fields)] == expected(hidden, alternate)
    per_calibration = np.asarray([correct[hidden[:, 0] == c].mean() for c in (0, 1)])
    return float(.8 * per_calibration.mean() + .2 * (per_calibration ** task.rounds).mean())


def study(first, draws):
    for draw, law in product(range(first, first+draws), REGIMES):
        altered, alternate = law == 'dynamics', law == 'objective'
        histories, actions, payoffs = assignments(draw, altered, alternate)
        for resets in PREFIXES:
            options = fit(histories[:resets], actions[:resets], payoffs[:resets])
            for arm, (fields, decisions) in options.items():
                gain = measure(fields, decisions, altered, alternate)
                yield dict(draw=draw, law=law, resets=resets, arm=arm, observed_fields=''.join(map(str, fields)), gain=gain,
                           contains_relevant=set(FIELDS[RELEVANT]) <= set(fields), size=len(fields))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['law'], r['resets'], r['arm']].append(r)
    for (law, resets, arm), cases in sorted(groups.items()):
        yield dict(law=law, resets=resets, arm=arm, draws=len(cases), mean_gain=mean(r['gain'] for r in cases),
                   passes_80=mean(r['gain']>=.8 for r in cases), contains_relevant=mean(r['contains_relevant'] for r in cases),
                   mean_fields=mean(r['size'] for r in cases))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=256)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--summary', type=Path, required=True)
    args = cli.parse_args()
    rows = list(study(args.first_draw, args.draws))
    write_csv(args.output, rows)
    write_csv(args.summary, list(summarize(rows)))
