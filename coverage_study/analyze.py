"""Score the frozen forecasts and the three supporting tests on held-out results."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from confirmatory.study import read_csv, read_json, write_json
from . import freeze
from .agents import STANDARD
from .predict import LOW, PASS, cells, load


BASELINES = 'heldout_score', 'guess', 'agent_mean', 'extrapolation', 'regression'
MAX_ERROR, MIN_IMPROVEMENT, DROP, MISLEAD, RESAMPLES = .08, .30, .15, .20, 10000
MIN_AGENTS = 2


def forecast_test(forecasts, observed, seed=0):
    """P1. Families are the resampling unit, since cells within a family are not independent."""
    rows = []
    agents = {row['agent'] for row in forecasts if row['forecast'] is not None}
    if len(agents) < MIN_AGENTS:
        return dict(passed=False, reason=f'{len(agents)} agents have a forecast and the test needs {MIN_AGENTS}')
    for row in forecasts:
        if row['forecast'] is None:
            continue
        key = row['agent'], row['family']
        # This comparison sees the held-out family's own low-demand scores. The forecast does not.
        shown = dict(row, heldout_score=float(np.mean([observed[*key, c] for c in LOW if (*key, c) in observed])))
        gain = observed[*key, row['demand']]
        rows.append((row['family'], abs(row['forecast']-gain), *(abs(shown[name]-gain) for name in BASELINES)))
    names = sorted({row[0] for row in rows})
    errors = np.array([[np.mean([row[i] for row in rows if row[0] == name]) for i in range(1, 2+len(BASELINES))] for name in names])
    means = errors.mean(0)
    best = 1+int(np.argmin(means[1:]))
    draws = np.random.default_rng(seed).integers(0, len(names), (RESAMPLES, len(names)))
    # The best comparison is chosen again in every resample, so choosing it costs nothing extra.
    resampled = errors[draws].mean(1)
    lift = resampled[:, 1:].min(1)-resampled[:, 0]
    interval = [float(x) for x in np.quantile(lift, (.025, .975))]
    improvement = float(1-means[0]/means[best]) if means[best] > 0 else 0.
    return dict(error=float(means[0]), comparison={n: float(e) for n, e in zip(BASELINES, means[1:], strict=True)},
                best=BASELINES[best-1], improvement=improvement, interval=interval, families=len(names), cells=len(rows),
                passed=bool(means[0] <= MAX_ERROR and improvement >= MIN_IMPROVEMENT and interval[0] > 0))


def brier(forecasts, observed):
    pairs = [(row['pass_chance'], observed[row['agent'], row['family'], row['demand']] >= PASS)
             for row in forecasts if row['pass_chance'] is not None]
    return float(np.mean([(chance-outcome)**2 for chance, outcome in pairs])) if pairs else None


def causal_test(observed, surface):
    """P2. Same horizon, decisions and randomness. Only the number of rules differs."""
    agents = {}
    for agent in STANDARD:
        names = sorted({f for a, f in surface if a == agent})
        if not names:
            continue
        one, twelve = (float(np.mean([observed[agent, f, c] for f in names])) for c in (1, 12))
        control = float(np.mean([surface[agent, f] for f in names]))
        agents[agent] = dict(one_rule=one, twelve_rules=twelve, twelve_cues_one_rule=control, drop=one-twelve,
                             recovered=(control-twelve)/(one-twelve) if one > twelve else 0.)
    held = [a for a, r in agents.items() if r['drop'] >= DROP and r['recovered'] >= .5]
    return dict(agents=agents, held=held, passed=len(held) >= 3)


def band_test(rows):
    """P3. The rule-limited learner earns k/c when it abstains and (1+k/c)/2 when it guesses."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['family'], int(row['demand']), int(row['limit']), int(row['guess'])].append(row)
    misses = []
    for key, group in grouped.items():
        gains = np.array([float(row['gain']) for row in group])
        noise = 4*np.sqrt(np.sum([float(row['error'])**2 for row in group]))/len(group)
        spread = 4*gains.std(ddof=1)/np.sqrt(len(gains)) if len(gains) > 1 else 0.
        if abs(gains.mean()-float(group[0]['expected'])) > max(noise, spread, .01):
            misses.append((*key, float(gains.mean()), float(group[0]['expected'])))
    return dict(cells=len(grouped), misses=misses, passed=bool(grouped) and not misses)


def misleading_test(observed):
    """P4. Agents that pass every held-out family at low demand and separate at demand 12."""
    names = sorted({a for a, _, _ in observed})
    tested = sorted({f for _, f, _ in observed})
    passing = [a for a in names if all(observed[a, f, c] >= PASS for f in tested for c in (1, 2))]
    high = {a: float(np.mean([observed[a, f, 12] for f in tested])) for a in passing}
    pairs = [(a, b, abs(high[a]-high[b])) for a, b in combinations(passing, 2) if abs(high[a]-high[b]) >= MISLEAD]
    return dict(passing=high, pairs=pairs, passed=bool(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='+', type=Path, help='held-out result files')
    parser.add_argument('--rule-learner', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze.require_predictions()
    frozen = read_json(freeze.PREDICTIONS)
    observed = cells(load(args.results))
    surface = defaultdict(list)
    for path in args.results:
        for row in read_csv(path):
            if row['demand'] == 'surface' and row['final'] == '1':
                surface[row['agent'], row['family']].append(float(row['gain']))
    surface = {key: float(np.mean(values)) for key, values in surface.items()}
    limited = [row for path in args.rule_learner for row in read_csv(path)]
    standard = {key: gain for key, gain in observed.items() if key[0] in STANDARD}
    verdict = dict(prediction=forecast_test(frozen['forecasts'], observed), brier=brier(frozen['forecasts'], observed),
                   causal=causal_test(standard, surface), band=band_test(limited), misleading=misleading_test(standard))
    write_json(args.output, verdict)
    print(json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
