"""Forecast complete-program proposal quality from offline randomized returns."""

import argparse
from collections import defaultdict
from functools import cache
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import beta

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_return_density as disclosed


TARGET, GRID = 48, 20
LOG_SIZES = 24, 48, 96, 192, 384, 768, 1536
LAWS = 'stationary', 'objective', 'dynamics'
ALPHA = .05


@cache
def resampled_hit(covered, logged):
    return 1. - (comb(logged-covered, TARGET) / comb(logged, TARGET) if logged-covered >= TARGET else 0.)


@cache
def lower_probability(covered, logged, contexts):
    return float(beta.ppf(ALPHA/(GRID*contexts), covered, logged-covered+1)) if covered else 0.


def forecast(contexts, gains, known_contexts):
    logged = len(gains)
    mass = 1. / known_contexts
    plug_in = unbiased = lower = 0.
    for context in range(known_contexts):
        observed = np.sort(gains[contexts == context])
        if not len(observed):
            continue
        treated = np.arange(len(observed), 0, -1)
        intervals = np.diff(observed, prepend=0.)
        plug_in += mass * float(intervals @ (1. - (1. - treated / logged)**TARGET))
        if logged >= TARGET:
            subdraw = np.asarray([resampled_hit(int(count), logged) for count in treated])
            unbiased += mass * float(intervals @ subdraw)
        for level in range(1, GRID+1):
            covered = len(observed) - int(np.searchsorted(observed, level/GRID, side='left'))
            probability = lower_probability(covered, logged, known_contexts)
            lower += mass / GRID * (1. - (1. - probability)**TARGET)
    return {'bootstrap_tail': plug_in, 'without_replacement': unbiased if logged >= TARGET else None,
            'simultaneous_lower': lower}


def evaluate(draws, seed):
    rng = np.random.default_rng(seed)
    for family, task in disclosed.TASKS.items():
        for law in LAWS:
            returns = tuple(disclosed.terminal_values(task, profile, law == 'dynamics', law == 'objective')
                            for profile in task.profile_support)
            values = np.asarray(returns)
            profiles, programs = values.shape
            exact = mean(disclosed.curve(group, 1. / profiles, TARGET) for group in returns)
            for draw in range(draws):
                chosen = rng.integers(profiles, size=LOG_SIZES[-1])
                programmed = rng.integers(programs, size=LOG_SIZES[-1])
                realized = values[chosen, programmed]
                for count in LOG_SIZES:
                    pred = forecast(chosen[:count], realized[:count], profiles)
                    yield dict(family=family, law=law, draw=draw, logs=count, exact=exact, **pred)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for arm in ('bootstrap_tail', 'without_replacement', 'simultaneous_lower'):
            if row[arm] is not None:
                groups[row['logs'], arm].append(row)
    for (count, arm), cases in sorted(groups.items()):
        false_pass = [r for r in cases if r['exact'] < .8]
        positive = [r for r in cases if r['exact'] >= .8]
        yield dict(logs=count, arm=arm, paths_forecast=TARGET, evaluations=len(cases),
                   bias=mean(r[arm]-r['exact'] for r in cases), mae=mean(abs(r[arm]-r['exact']) for r in cases),
                   false_pass_rate=mean(r[arm]>=.8 for r in false_pass), sensitivity=mean(r[arm]>=.8 for r in positive),
                   exceeds_exact=mean(r[arm]>r['exact']+1e-10 for r in cases))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draws', type=int, default=256)
    cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--summary', type=Path, required=True)
    args = cli.parse_args()
    outcomes = list(evaluate(args.draws, args.seed))
    write_csv(args.output, outcomes)
    write_csv(args.summary, list(summarize(outcomes)))
