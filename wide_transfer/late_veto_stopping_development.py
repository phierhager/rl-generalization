"""Spend targeted protected comparisons only until their decision is supported."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from scipy.stats import binomtest

from confirmatory.study import write_csv
from wide_transfer.allocated_repair import ARMS
from wide_transfer.feedback_composition import followup_program
from wide_transfer.late_veto_learning_development import FIT_RESETS, METHODS as MODE, VALIDATION_RESETS, assess, cases, observations
from wide_transfer.monitored_composition_evaluation import live_at


METHODS = ('fixed_fit_and_check', 'early_nomination', 'early_nomination_and_check')
BET_MIXTURE = ((.80, 1.), (.15, .9), (.05, .7))
ALPHA = .05


def nomination(samples, early):
    bad = Counter()
    for index, (_, time, harm) in enumerate(samples, 1):
        if harm and time is not None:
            bad[time] += 1
            if early and bad[time] == 3:
                return time, index
    best = max(sorted(bad), key=bad.get) if bad else None
    return (best if best is not None and bad[best] >= 3 else None), len(samples)


def evidence(helped, hurt):
    return sum(weight * (2. * chance)**helped * (2. * (1. - chance))**hurt for weight, chance in BET_MIXTURE)


def compare(before, after, stopped):
    helped = hurt = 0
    count = len(before)
    for index, (old, new) in enumerate(zip(before, after, strict=True), 1):
        helped += old[-1] and not new[-1]
        hurt += new[-1] and not old[-1]
        if stopped:
            if evidence(helped, hurt) >= 1. / ALPHA:
                return True, index, helped, hurt
            if evidence(helped + count - index, hurt) < 1. / ALPHA:
                return False, index, helped, hurt
    accepted = helped + hurt > 0 and binomtest(helped, helped + hurt, alternative='greater').pvalue <= ALPHA
    return bool(accepted), count, helped, hurt


def evaluate(row):
    family, draw = row['family'], row['draw']
    ledger = row['arms'][ARMS[-1]]
    repair, clock = ledger['repair'], row['clocks'][-1]
    if not (repair and repair['approved'] and row['switch'] <= repair['start'] <= repair['finish'] <= clock):
        return []
    lease = live_at(ledger['timeline'], repair['finish'])
    if lease is None or not followup_program(lease[0]) or len(lease[0][1][-1]) != 2:
        return []
    width = row['ceiling'] - row['baseline']['value']
    seed = f'stopped-veto:{family}:{draw}'
    law, aligned = 'misdirected', MODE[-1]
    fit_costs = []
    samples, _ = observations(family, law, lease, f'fit:{seed}', FIT_RESETS, aligned, charges=fit_costs)
    old_costs, old = [], None
    trials, assessments, result = {}, {}, []
    for method in METHODS:
        proposed, fit_resets = nomination(samples, early=method != METHODS[0])
        approved = None
        kept, helped, hurt, validation_cost = 0, 0, 0, 0
        if proposed is not None:
            if old is None:
                old, _ = observations(family, law, lease, f'check:{seed}', VALIDATION_RESETS, aligned, charges=old_costs)
            if proposed not in trials:
                costs = []
                changed, _ = observations(family, law, lease, f'check:{seed}', VALIDATION_RESETS, aligned,
                                          veto=proposed, charges=costs)
                trials[proposed] = changed, costs
            candidate, changed_costs = trials[proposed]
            accepted, kept, helped, hurt = compare(old, candidate, stopped=method == METHODS[-1])
            validation_cost = old_costs[kept - 1] + changed_costs[kept - 1]
            if accepted:
                approved = proposed
        for regime in ('dynamics', law):
            if (regime, approved) not in assessments:
                assessments[regime, approved] = assess(family, lease, seed, regime, width, approved)
            score = assessments[regime, approved]
            result.append(dict(family=family, draw=draw, method=method, law=regime, nominated=proposed,
                               approved=approved, fit_resets=fit_resets, check_pairs=kept, helped=helped, hurt=hurt,
                               fit_interactions=fit_costs[fit_resets - 1], check_interactions=validation_cost, **score))
    return result


def report(source, output):
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [row for batch in pool.map(evaluate, cases(source, cohort=22), chunksize=1) for row in batch]
    groups, summary = defaultdict(list), []
    for row in rows:
        groups[row['family'], row['law'], row['method']].append(row)
    for (family, law, method), matched in groups.items():
        approved = [row['approved'] is not None for row in matched]
        summary.append(dict(family=family, law=law, method=method, draws=len(matched), approved=sum(approved),
                            mean_fit_resets=mean(row['fit_resets'] for row in matched),
                            mean_check_pairs=mean(row['check_pairs'] for row in matched),
                            mean_interactions=mean(row['fit_interactions'] + row['check_interactions'] for row in matched),
                            checked_losses_avoided=sum(row['helped'] for row in matched),
                            checked_losses_induced=sum(row['hurt'] for row in matched),
                            oracle_share=mean(row['oracle_share'] for row in matched),
                            raw_episode_harm=mean(row['episode_harm'] for row in matched),
                            forced_repair_losses=sum(row['forced_repair_losses'] for row in matched)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
