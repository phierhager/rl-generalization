"""Test whether small current-law probes can improve a still-productive numeric policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import live_ordinary_readout_credit_development as live
from wide_transfer import live_ordinary_readout_credit_external as disclosed
from wide_transfer import predictable_terminal_credit_development as credit
from wide_transfer.first_disagreement_comparison import protected
from wide_transfer.live_ordinary_readout_credit_external_tasks import DELTA, FROST


NAMESPACE = 'engineering-protected-numeric-challenger'
DRAWS, BUDGETS = range(2306140, 2306156), (16, 32, 64)
ARMS = 'incumbent', 'cold_refit', 'anchored_refit'
CASES = tuple(product((FROST, DELTA), ('stationary', 'dynamics', 'objective')))
MARGIN, SCREEN, ASSESS = .05, 6, 24


def screen(trials, offers, seed):
    rng = Random(seed)
    order = list(range(len(offers))) * (SCREEN // len(offers))
    rng.shuffle(order)
    actors = tuple(credit.ordinary.credit.DeadlineController(policy) for policy in offers)
    samples = [[] for _ in actors]
    for arm in order:
        checked = trials.sample(actors[arm], 'protected_numeric_challenger')
        if checked is None:
            raise ValueError('each prospective replacement must finish the same protected comparisons')
        samples[arm].append(checked[1])
    return samples


def challenger(history, incumbent, commands, fallback, horizon):
    geometry = live.select_layout(history, commands, fallback)
    if geometry is None or any(not any(action in commands and geometry.features(word) is not None
                                       for word, action in zip(words[:len(actions)], actions, strict=True))
                               for words, actions, _ in history):
        return incumbent, incumbent, False
    aligned = geometry.fields == incumbent.geometry.fields and tuple(geometry.tags) == tuple(incumbent.geometry.tags)
    estimates, _ = credit.fit(history, geometry, commands, horizon, anchor=incumbent.weights if aligned else None)
    cold = live.Policy(geometry, estimates[1], commands, fallback)
    anchored = live.Policy(geometry, estimates[2], commands, fallback) if aligned else cold
    return cold, anchored, aligned


def evaluate(case):
    (family, law), draw = case
    seed = f'{NAMESPACE}:{family}:{draw}'
    acquire = credit.ordinary.credit.protected_scout
    (archive, commands, fallback, horizon, _, _), archived_charge = acquire(
        disclosed, (family, 'stationary', draw), f'{seed}:archive', count=48, with_witness=False)
    geometry = live.select_layout(archive, commands, fallback)
    if geometry is None:
        return [dict(family=family, law=law, draw=draw, fitting_resets=count, source_policy=False) for count in BUDGETS]
    source, _ = credit.fit(archive, geometry, commands, horizon)
    incumbent = live.Policy(geometry, source[0], commands, fallback)
    (current, observed_commands, _, _, _, lengths), _ = acquire(disclosed, (family, law, draw), f'{seed}:current',
                                                                count=max(BUDGETS), with_witness=False)
    if observed_commands != commands:
        raise ValueError('the current scope must present the same allowed command catalogue')
    results = []
    floor, ceiling = disclosed.FAMILIES[family].baseline, disclosed.ceiling(family, law)
    for count in BUDGETS:
        cold, anchored, aligned = challenger(current[:count], incumbent, commands, fallback, horizon)
        policies = incumbent, cold, anchored
        measured, spent = protected(disclosed, family, law, f'{seed}:screen', SCREEN,
                                    lambda trials, _: screen(trials, policies, f'{seed}:order'))
        promising = [arm for arm in (1, 2) if min(measured[arm]) >= mean(measured[0]) + MARGIN * (1. - floor)]
        selected = max(promising, key=lambda arm: (mean(measured[arm]), -arm), default=0)
        returns = []
        for policy in policies:
            (paid,), _ = credit.ordinary.gather(disclosed, family, law, f'{seed}:assessment', (policy,), ASSESS,
                                                'fresh_numeric_challenger_assessment')
            returns.append(paid)
        gains = tuple((mean(paid) - floor) / (ceiling - floor) for paid in returns)
        results.append(dict(family=family, law=law, draw=draw, fitting_resets=count, source_policy=True,
                            aligned_numeric=aligned, chosen=ARMS[selected], incumbent=gains[0], cold_refit=gains[1],
                            anchored_refit=gains[2], selected_gain=gains[selected], best_assessed=max(gains),
                            archive_charge=archived_charge, fit_charge=sum(lengths[:count]), screen_charge=spent,
                            raw_loss=any(min(paid) < floor for paid in returns)))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, product(CASES, DRAWS)) for row in group])
