"""Estimate localized policy effects from protected whole-episode assignments."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import protected_numeric_challenger_development as base
from wide_transfer.first_disagreement_comparison import protected


NAMESPACE = 'engineering-randomized-policy-disagreements'
DRAWS = range(2306220, 2306236)
CONTROL, COMPOSED = 'full_policy_comparison', 'randomized_disagreement_composition'
FIT, PROBES, MAX_CONTEXTS = 16, 16, 8
CASES = (*base.CASES, (base.FROST, 'observation'), (base.DELTA, 'observation'))
live, credit = base.live, base.credit


class ContextPolicy(live.Policy):
    def __init__(self, incumbent, donor, contexts):
        super().__init__(incumbent.geometry, incumbent.weights, incumbent.commands, incumbent.fallback)
        self.donor, self.contexts = donor, frozenset(contexts)

    def action(self, state, remaining, abort=False):
        if abort or type(state) is not int or state < 0:
            return self.fallback
        group, _, _ = self.geometry.separate(state)
        if group in self.contexts:
            return self.donor.action(state, remaining)
        return super().action(state, remaining)


def frequent_disagreement(history, incumbent, donor):
    counts = Counter(incumbent.geometry.separate(word)[0]
                     for words, actions, _ in history
                     for word, command in zip(words[:len(actions)], actions, strict=True)
                     if command in incumbent.commands and incumbent.geometry.features(word) is not None
                     and incumbent.action(word, 2) != donor.action(word, 2))
    return tuple(group for group, _ in counts.most_common(MAX_CONTEXTS))


def compose(trials, incumbent, donor, contexts, seed):
    rng = Random(seed)
    contrasts, outcome = [], []
    for _ in range(PROBES // 2):
        signs = tuple(1 if rng.getrandbits(1) else -1 for _ in contexts)
        outcomes = {}
        orientations = (1, -1) if rng.getrandbits(1) else (-1, 1)
        for orientation in orientations:
            changed = [group for group, sign in zip(contexts, signs, strict=True) if sign == orientation]
            candidate = live.live.DeadlineController(ContextPolicy(incumbent, donor, changed))
            evidence = trials.sample(candidate, 'randomized_disagreement_probe')
            if evidence is None:
                raise ValueError('the whole-episode interventions require complete protected receipts')
            outcomes[orientation] = evidence[1]
        contrasts.append(signs)
        outcome.append((outcomes[1] - outcomes[-1]) / 2)
    effects = np.asarray(contrasts).T @ np.asarray(outcome) / len(outcome)
    selected = tuple(group for group, effect in zip(contexts, effects, strict=True) if effect > 0)
    return ContextPolicy(incumbent, donor, selected), tuple(map(float, effects))


def screen(trials, candidates, count, seed):
    order = [i % len(candidates) for i in range(count)]
    Random(seed).shuffle(order)
    samples = [[] for _ in candidates]
    for rank in order:
        outcome = trials.sample(live.live.DeadlineController(candidates[rank]), 'whole_policy_comparison')
        if outcome is None:
            raise ValueError('each complete candidate screen needs a protected receipt')
        samples[rank].append(outcome[1])
    threshold = mean(samples[0]) + base.MARGIN * (1. - trials.floor)
    eligible = [index for index in range(1, len(candidates)) if min(samples[index][-2:]) >= threshold]
    return max(eligible, key=lambda index: (mean(samples[index]), -index), default=0), samples


def evaluate(case):
    (family, law), draw = case
    panel = base.disclosed
    seed = f'{NAMESPACE}:{family}:{draw}'
    scout = credit.ordinary.credit.protected_scout
    (archive, commands, fallback, horizon, _, _), _ = scout(
        panel, (family, 'stationary', draw), f'{seed}:archive', count=48, with_witness=False)
    geometry = live.select_layout(archive, commands, fallback)
    if geometry is None:
        return [dict(family=family, law=law, draw=draw, arm=arm, identified=False) for arm in (CONTROL, COMPOSED)]
    weights, _ = credit.fit(archive, geometry, commands, horizon)
    incumbent = live.Policy(geometry, weights[0], commands, fallback)
    (current, _, _, _, _, _), source_charge = scout(panel, (family, law, draw), f'{seed}:current',
                                                   count=FIT, with_witness=False)
    cold, anchored, aligned = base.challenger(current, incumbent, commands, fallback, horizon)
    candidates = (incumbent, cold, anchored)
    contexts = frequent_disagreement(current, incumbent, cold) if aligned else ()
    floor = panel.FAMILIES[family].baseline
    width = panel.ceiling(family, law) - floor

    def measure(policy):
        (values,), _ = credit.ordinary.gather(panel, family, law, f'{seed}:assessment',
                                              (policy,), base.ASSESS, 'disagreement_composition_assessment')
        return (mean(values) - floor) / width, min(values) < floor

    def choose(trials, _cap, arm):
        options, effects = candidates, ()
        if arm == COMPOSED and contexts:
            hybrid, effects = compose(trials, incumbent, cold, contexts, f'{seed}:directions')
            options = incumbent, cold, anchored, hybrid
            # Eight independent screen returns give each of four policies equal representation.
            index, _ = screen(trials, options, 8, f'{seed}:bank')
        else:
            index, _ = screen(trials, options, PROBES + 8, f'{seed}:bank')
        return options[index], effects, index

    results = []
    initial, initial_loss = measure(incumbent)
    for arm in (CONTROL, COMPOSED):
        (selected, effects, index), charge = protected(panel, family, law, f'{seed}:comparison', PROBES + 8,
                                                        lambda trials, cap: choose(trials, cap, arm))
        checked, raw = measure(selected)
        results.append(dict(family=family, law=law, draw=draw, arm=arm, identified=True, aligned=aligned,
                            contexts=len(contexts), positive=sum(effect > 0 for effect in effects),
                            selected=('incumbent', 'cold', 'anchored', 'composed')[index],
                            incumbent=initial, gain=checked, raw_loss=raw or initial_loss, source_charge=source_charge,
                            comparison_charge=charge, signed_effects=effects))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    cases = product(CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
