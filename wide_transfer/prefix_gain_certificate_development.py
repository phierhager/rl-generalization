"""Use randomized-prefix adjustment in an anytime comparison of policy gains."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from confirmatory.study import write_csv
from wide_transfer import randomized_prefix_comparison as development


NAMESPACE = 'disclosed-prefix-gain-certificate'
BUDGETS = 64, 128, 256, 512
ALPHA, BETS = .05, np.array([.02, .04, .08, .16, .32, .64])


def certify(scores):
    if np.any(np.abs(scores) > 2. + 1e-10):
        raise ValueError('the bounded comparison score must lie in [-2, 2]')
    factors = 1 + np.stack((scores, -scores))[:, :, None] * BETS / 2.
    sequential = logsumexp(np.cumsum(np.log(factors), axis=1), axis=2) - np.log(len(BETS))
    crossed = np.argwhere(sequential >= np.log(2. / ALPHA))
    if not len(crossed):
        return None, 0
    side, index = min(crossed, key=lambda pair: pair[1])
    return int(index) + 1, 1 if side == 0 else -1


def evaluate(identity):
    family, law, draw = identity
    design = development.selection.earlier if family == development.selection.GRAPH else development.selection.recent
    stream = []
    summarize = development.estimate

    def keep(returns, forecasts, assignments):
        sign = np.where(assignments, 1., -1.)
        direct = 2 * sign * (returns - forecasts[:, 0])
        adjusted = direct - sign * (forecasts[:, 1] + forecasts[:, 2] - 2. * forecasts[:, 0])
        stream.extend((('constant', direct), ('contextual', adjusted)))
        return summarize(returns, forecasts, assignments)

    total = max(BUDGETS)
    with patch.multiple(development, TRIALS=total, BUDGETS=(total,), estimate=keep):
        row, = development.evaluate_on(design, identity, NAMESPACE, details=True)
    base = dict(family=family, law=law, draw=draw, fitted=row['fitted'])
    if not stream:
        return [dict(base, rule=rule, comparisons=budget, certified=False)
                for rule, budget in product(('constant', 'contextual'), BUDGETS)]
    if len(stream) != 2:
        raise ValueError('compare both estimators on one identical randomized outcome stream')
    rows = []
    span = design.FAMILIES[family].horizon + 1
    for rule, scores in stream:
        step, side = certify(scores)
        for budget in BUDGETS:
            passed = step is not None and step <= budget
            gain = row['joint_gain'] if passed and side > 0 else row['additive_gain']
            rows.append(dict(base, rule=rule, comparisons=budget, certified=passed,
                             direction=row['direction'], sign=side if passed else 0,
                             matched_gain=gain, interaction_cap=span * (step if passed else budget),
                             assessed_charge=row['assessed']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product((development.selection.GRAPH, development.selection.SPECTROMETRY),
                    ('stationary', 'dynamics', 'objective'), range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
