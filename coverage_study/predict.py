"""Forecast held-out gain at high demand from calibration families at low demand."""

import argparse
from collections import defaultdict
from math import erf, sqrt
from pathlib import Path

import numpy as np

from confirmatory.study import read_csv, write_json
from . import families, freeze
from .agents import STANDARD


LOW, HIGH, PASS = (1, 2, 3, 4), (6, 12), .80
SELECT_FROM, SELECT_ON = (1, 2), (3, 4)
LAWS = 'capacity', 'budget'
GUESS = .5


def load(paths):
    rows = []
    for path in paths:
        for row in read_csv(path):
            if row['demand'] != 'surface':
                rows.append(dict(row, demand=int(row['demand']), seed=int(row['seed']), final=int(row['final']),
                                 gain=float(row['gain']), interactions=float(row['interactions'])))
    return rows


def cells(rows):
    """Mean final gain over seeds, by agent, family and demand."""
    grouped = defaultdict(list)
    for row in rows:
        if row['final']:
            grouped[row['agent'], row['family'], row['demand']].append(row['gain'])
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def capacity(rows, agent, demands, abstain=True):
    """Coverage implied by the cells that fell short: K = (2g-1)c. Without a failure K is unknown."""
    found = [(2*gain-1)*c for (a, _, c), gain in cells(rows).items() if a == agent and c in demands and gain < PASS]
    if not found:
        return None if abstain else lambda c: 1.
    rules = max(0., float(np.median(found)))
    return lambda c: (1+min(rules, c)/c)/2


def budget(rows, agent, demands, abstain=True):
    """G(c, B) = G(1, B/c), read off the learning curve at demand one."""
    failed = any(a == agent and c in demands and gain < PASS for (a, _, c), gain in cells(rows).items())
    single = [row for row in rows if row['agent'] == agent and row['demand'] == 1]
    totals = {}
    for row in single:
        totals[row['family']] = max(totals.get(row['family'], 0.), row['interactions'])
    curve = defaultdict(list)
    for row in single:
        curve[round(np.log2(row['interactions']/totals[row['family']]), 2)].append(row['gain'])
    if abstain and not failed:
        return None
    share = np.array(sorted(curve))
    gain = np.array([np.mean(curve[s]) for s in share])
    return lambda c: float(np.interp(-np.log2(c), share, gain))


def competent(rows, names):
    """Agents that pass at demand one. Forecasting that a guessing agent will guess proves nothing."""
    observed = cells(rows)
    return [name for name in names
            if np.mean([gain for (a, _, c), gain in observed.items() if a == name and c == 1] or [0.]) >= PASS]


def choose_law(rows, names):
    """Pick one law for the whole study by forecasting demands 3 and 4 from demands 1 and 2."""
    observed = cells(rows)
    errors = {}
    for law in LAWS:
        gaps = []
        for agent in names:
            # Neither law abstains here, so both are scored on the same cells.
            model = globals()[law](rows, agent, SELECT_FROM, abstain=False)
            gaps += [abs(model(c)-gain) for (a, _, c), gain in observed.items() if a == agent and c in SELECT_ON]
        errors[law] = float(np.mean(gaps))
    return min(LAWS, key=lambda law: errors[law]), errors


def descriptors(family):
    return [np.log(family.horizon), family.accuracy, family.live, family.queries, len({s for q, _ in family.evidence[0] for s in q})]


def comparisons(rows, names, registry):
    """Forecasts that do not use the theory. `heldout_score` is added later, from held-out data."""
    observed = {key: gain for key, gain in cells(rows).items() if key[2] in LOW and key[0] in names}
    forecasts = {}
    inputs = [[*descriptors(registry[f]), *(a == name for name in names)] for a, f, _ in observed]
    design, target = np.array(inputs, float), np.array(list(observed.values()))
    centre, scale = design.mean(0), design.std(0)+1e-9
    scaled = (design-centre)/scale
    weights = np.linalg.solve(scaled.T@scaled+np.eye(scaled.shape[1]), scaled.T@(target-target.mean()))
    for agent in names:
        own = [(c, gain) for (a, _, c), gain in observed.items() if a == agent]
        slope, level = np.polyfit(np.log2([c for c, _ in own]), [gain for _, gain in own], 1)
        forecasts[agent] = dict(
            guess=lambda f, c: GUESS,
            agent_mean=lambda f, c, m=float(np.mean([g for _, g in own])): m,
            extrapolation=lambda f, c, s=slope, l=level: float(np.clip(l+s*np.log2(c), GUESS, 1)),
            regression=lambda f, c, a=agent: float(np.clip(target.mean()+(
                (np.array([*descriptors(registry[f]), *(a == name for name in names)], float)-centre)/scale)@weights, GUESS, 1)))
    return forecasts


def predict(rows, targets, registry):
    names = [name for name in STANDARD if any(row['agent'] == name for row in rows)]
    low = [row for row in rows if row['demand'] in LOW]
    if any(registry[row['family']].split == 'heldout' for row in rows):
        raise ValueError('forecasts may only use calibration families')
    others = comparisons(low, names, registry)
    names = competent(low, names)
    if not names:
        raise ValueError('no agent passes at demand 1 in calibration, so there is nothing to forecast')
    law, errors = choose_law(low, names)
    observed = cells(low)
    forecasts, residuals = [], []
    for agent in names:
        model = globals()[law](low, agent, LOW)
        if model:
            residuals += [model(c)-gain for (a, _, c), gain in observed.items() if a == agent]
        for family in targets:
            for demand in HIGH:
                row = dict(agent=agent, family=family.name, demand=demand, forecast=model(demand) if model else None)
                forecasts.append(dict(row, **{name: f(family.name, demand) for name, f in others[agent].items()}))
    spread = max(.02, float(np.std(residuals))) if residuals else None
    for row in forecasts:
        # An agent that never failed is certified to demand 4 and gets no forecast above it.
        row['pass_chance'] = None if row['forecast'] is None else .5*(1+erf((row['forecast']-PASS)/(spread*sqrt(2))))
    return dict(law=law, selection_error=errors, spread=spread, forecasts=forecasts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='+', type=Path, help='calibration result files')
    parser.add_argument('--budget', type=int, required=True)
    parser.add_argument('--settings', type=Path)
    args = parser.parse_args()
    freeze.ready()
    registry = families.registry()
    output = predict(load(args.results), families.split('heldout'), registry)
    write_json(freeze.PREDICTIONS, output)
    freeze.seal(args.budget, args.settings, args.results)
    print(f"law {output['law']}, selection errors {output['selection_error']}")
