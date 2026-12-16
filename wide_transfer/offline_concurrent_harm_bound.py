"""Bound deployment risk from offline coverage of a stochastic loss trigger."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.concurrent_fault_information_bound import WAIT
from wide_transfer import offline_concurrent_binding_development as known
from wide_transfer.study import upper_binomial


NAMESPACE = 'disclosed-concurrent-stochastic-loss'
ALPHA = .05
LOSS_RATES = 0., .35, 1.
ARMS = 'empirical_trigger_risk', 'uniform_trigger_interval'


def choose(mapping, maximum_rate):
    bind = [((WAIT, action) if action != WAIT else (action,)) for action in mapping]
    feasible = []
    for program in product(*bind):
        ordinary, stressed, triggered = known.nominal_and_stressed(program)
        loss_upper = float(triggered) * maximum_rate
        if loss_upper <= float(known.HARM_CAP):
            lower = float(ordinary) + maximum_rate * float(stressed - ordinary)
            feasible.append((lower, program, loss_upper))
    return max(feasible)


def log_measurements(histories, shocks, eta):
    survivors = np.ones(len(known.TABLES), dtype=bool)
    triggered = observed = 0
    for count in range(known.PREFIXES[-1] + 1):
        if count:
            states, commands, hit_trigger = histories[count - 1]
            failed = hit_trigger and shocks[count - 1] < eta
            triggered += hit_trigger
            observed += failed
            # A fault replaces the graded reward, so this record supplies only harm evidence.
            if not failed:
                actual = sum(known.TARGET[state] == command for state, command in zip(states, commands, strict=True))
                survivors &= (known.TABLES[:, states] == np.asarray(commands)).sum(axis=1) == actual
        if count not in known.PREFIXES:
            continue
        admitted_models = known.TABLES[survivors]
        yield count, known.consensus(admitted_models), len(admitted_models), triggered, observed


def evaluate(histories, shocks, eta):
    for count, mapping, models, triggered, observed in log_measurements(histories, shocks, eta):
        bounds = (observed / triggered if triggered else 0.,
                  upper_binomial(observed, triggered, ALPHA) if triggered else 1.)
        for arm, maximum in zip(ARMS, bounds, strict=True):
            lower, candidate, upper = choose(mapping, maximum)
            ordinary, stress, reach = known.nominal_and_stressed(candidate)
            harm = float(reach) * eta
            gain = float(ordinary) + eta * float(stress - ordinary)
            yield dict(arm=arm, logs=count, loss_rate=eta, models=models, covered_triggers=triggered,
                       observed_losses=observed, rate_upper=maximum, coverage=maximum >= eta,
                       selected=candidate != known.SAFE, actual_gain=gain, announced_gain_lower=lower,
                       actual_harm=harm, announced_harm_upper=upper, exceeds_harm=harm > float(known.HARM_CAP))


def matched_logs(first, draws, namespace):
    for draw, logger in product(range(first, first + draws), known.LOGGERS):
        seed = f'{namespace}:{draw}'
        histories = tuple(known.logs(seed, logger))
        rng = Random(f'{seed}:terminal-fault')
        shocks = tuple(rng.random() for _ in histories)
        yield draw, logger, histories, shocks


def study(first, draws):
    for draw, logger, histories, shocks in matched_logs(first, draws, NAMESPACE):
        for eta in LOSS_RATES:
            for result in evaluate(histories, shocks, eta):
                yield dict(draw=draw, logger=logger, **result)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['logger'], row['arm'], row['loss_rate'], row['logs']].append(row)
    for (logger, arm, eta, count), cases in sorted(groups.items()):
        yield dict(logger=logger, arm=arm, loss_rate=eta, logs=count, draws=len(cases),
                   **{field: mean(case[field] for case in cases) for field in (
                       'covered_triggers', 'observed_losses', 'rate_upper', 'coverage', 'selected',
                       'actual_gain', 'announced_gain_lower', 'actual_harm', 'announced_harm_upper', 'exceeds_harm')})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=256)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--summary', type=Path)
    args = cli.parse_args()
    outcomes = list(study(args.first_draw, args.draws))
    write_csv(args.output, outcomes)
    if args.summary:
        write_csv(args.summary, list(summarize(outcomes)))
