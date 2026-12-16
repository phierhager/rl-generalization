"""Test whether ordinary histories can replace matched reset contexts for readout repair."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import public_pulse_chart_development as pulse


DRAWS = range(2308430, 2308442)
LAGS = 1, 2, 3
GAP_LIMIT, CANDIDATE_LIMIT = 4, 6


def context_differences(histories, commands, lag):
    known = {command: index for index, command in enumerate(commands)}
    groups = defaultdict(lambda: defaultdict(set))
    for observations, actions, _ in histories:
        words = tuple(map(pulse.readouts.unwrap, observations))
        for age, (before, after, command) in enumerate(zip(words, words[lag:], actions)):
            if command in known and type(before) is int and type(after) is int and before >= 0 and after >= 0:
                groups[before, tuple(actions[age + 1:age + lag])][known[command]].add(after)
    cells = {(i, j): Counter() for i, j in combinations(range(len(commands)), 2)}
    for group in groups.values():
        for (left, right), histogram in cells.items():
            if left in group and right in group:
                histogram.update({b - a for a, b in product(group[left], group[right])})
    return cells


def possible_moduli(votes, maximum):
    for histogram in votes.values():
        ordered = sorted(histogram, key=lambda gap: (-histogram[gap], gap))
        positive = [gap for gap in ordered if gap > 0][:GAP_LIMIT]
        negative = [gap for gap in ordered if gap < 0][:GAP_LIMIT]
        yield from (hi - lo for hi, lo in product(positive, negative) if maximum < hi - lo <= np.iinfo(np.int32).max)


def residue_hypotheses(votes, modulus, command_count):
    residues = {pair: Counter() for pair in votes}
    for pair, histogram in votes.items():
        for difference, count in histogram.items():
            residues[pair][difference % modulus] += count
    anchored = [sorted(residues[0, i], key=lambda gap: (-residues[0, i][gap], gap))[:2]
                for i in range(1, command_count)]
    for selected in product(*anchored):
        effects = np.array((0, *selected), dtype=np.int64)
        sizes = [histogram[int((effects[j] - effects[i]) % modulus)] for (i, j), histogram in residues.items()]
        if min(sizes) >= 2:
            for _, inverse, labels in pulse.ordered_effects(modulus, effects):
                yield sum(sizes), modulus, inverse, tuple(map(int, labels))


def shortlist(votes, command_count, max_reading):
    immediate = votes[0]
    moduli = {modulus for vote in votes for modulus in possible_moduli(vote, max_reading)}
    candidates = sorted({result for modulus in moduli for result in residue_hypotheses(immediate, modulus, command_count)},
                        key=lambda result: (-result[0], *result[1:]))
    return tuple((modulus, inverse, np.asarray(labels)) for _, modulus, inverse, labels in candidates[:CANDIDATE_LIMIT]), len(moduli)


def evaluate(identity):
    family, law, draw = identity
    panel, seed = pulse.readouts.FAMILIES[family], f'engineering-unpaired-public-chart:{family}:{law}:{draw}'
    scout = pulse.model.CREDIT.ordinary.credit.protected_scout
    (training, commands, fallback, horizon, _, _), fit_charge = scout(
        panel, identity, f'{seed}:training', count=pulse.FIT, with_witness=False)
    (checking, _, _, _, _, _), check_charge = scout(
        panel, identity, f'{seed}:validation', count=pulse.VALIDATE, with_witness=False)
    fit, held = pulse.evidence(training, commands), pulse.evidence(checking, commands)
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline

    def measure(actor):
        if actor is None:
            return None
        records, _ = pulse.review.probe(panel, family, law, f'{seed}:assessment', actor, pulse.ASSESS)
        return (mean(paid for _, _, paid in records) - floor) / span

    reference = measure(pulse.fit_actor(None, training, commands, fallback, horizon))
    cache, rows = {}, []
    votes = [context_differences(training, commands, lag) for lag in LAGS]
    for allowed in (1, max(LAGS)):
        hypotheses, examined = shortlist(votes[:allowed], len(commands), int(fit[0].max())) if fit is not None else ((), 0)
        chart, verified, _, fitting = pulse.choose_hypothesis(fit, held, hypotheses) if hypotheses else (None, False, 0, 0)
        if verified and chart not in cache:
            cache[chart] = measure(pulse.fit_actor(chart, training, commands, fallback, horizon))
        rows.append(dict(family=family, law=law, draw=draw, allowed_lags=allowed,
                         fit_charge=fit_charge, validation_charge=check_charge, observed_moduli=examined,
                         echo_hypotheses=len(hypotheses), fitting=fitting, verified=verified,
                         original_gain=reference, decoded_gain=cache[chart] if verified else None))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = product(pulse.readouts.FAMILIES, ('dynamics', 'observation'), DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(evaluate, roster) for row in rows])
