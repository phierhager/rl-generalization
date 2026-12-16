"""Compare action randomization toward the incumbent's relevant alternatives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import protected_numeric_challenger_development as base
from wide_transfer.first_disagreement_comparison import protected
from wide_transfer.history_return_contrast_development import unwrap


UNIFORM, AROUND, PAIR = ARMS = 'uniform', 'incumbent_centered', 'top_two'
NAMESPACE = 'engineering-decision-directed-credit'
DRAWS = range(2306190, 2306206)
BUDGETS = 16, 32, 48
CASES = (*base.CASES, (base.FROST, 'observation'), (base.DELTA, 'observation'))
credit, live = base.credit, base.live


class Explorer:
    table, guards = {}, {}

    def __init__(self, incumbent, arm, seed):
        self.policy, self.arm = incumbent, arm
        self.commands, self.fallback = incumbent.commands, incumbent.fallback
        self.representation = self
        self.uniform = np.full(len(self.commands), 1. / len(self.commands))
        self.random = Random(seed)
        self.requested = []

    def distribution(self, observation):
        features = self.policy.geometry.features(observation)
        if self.arm == UNIFORM or features is None:
            return self.uniform
        ranked = np.argsort(-(features @ self.policy.weights), kind='stable')
        if self.arm == AROUND:
            probability = .25 * self.uniform
            probability[ranked[0]] += .75
        elif self.arm == PAIR:
            probability = .25 * self.uniform
            probability[ranked[:2]] += .375
        else:
            raise ValueError('choose a registered protected action randomization')
        return probability

    def start(self, observation):
        return unwrap(observation)

    def advance(self, _state, _command, observation):
        return self.start(observation)

    def action(self, state, _remaining, abort=False):
        if abort:
            command = self.fallback
        else:
            command = self.random.choices(self.commands, weights=self.distribution(state), k=1)[0]
        self.requested.append(command)
        return command


def fit(history, geometry, explorer, horizon, *, anchor):
    labels, vectors, moments, conditional_entropy = [], [], [], []
    commands = explorer.commands
    index = {command: i for i, command in enumerate(commands)}
    identity = np.eye(len(commands))
    for words, applied, payout in history:
        contextual, actions, assignment = [], [], []
        for word, executed in zip(words[:len(applied)], applied, strict=True):
            if executed not in index or (features := geometry.features(word)) is None:
                continue
            contextual.append(features)
            actions.append(identity[index[executed]])
            assignment.append(explorer.distribution(word))
        if not contextual:
            return None
        x, chosen, probability = map(np.asarray, (contextual, actions, assignment))
        deviations = chosen - probability
        vectors.append((x.T @ deviations / horizon).ravel())
        weight_covariance = probability[:, :, None] * (identity[None, :, :] - probability[:, None, :])
        moments.append(np.einsum('ti,tj,tab->iajb', x, x, weight_covariance, optimize=True))
        conditional_entropy.extend(-np.sum(probability * np.log(probability), axis=1))
        labels.append(payout)
    matrix = np.asarray(vectors)
    centered = np.asarray(labels) - mean(labels)
    score = (matrix.T @ centered) * len(matrix) / (len(matrix) - 1.)
    penalty = credit.ordinary.credit.returns.PENALTY
    covariance = np.sum(moments, axis=0).reshape(score.size, score.size) / horizon**2
    system = covariance + penalty * np.eye(score.size)
    right = np.column_stack((score, score + penalty * anchor.ravel())) if anchor is not None else score[:, None]
    result = tuple(vector.reshape(-1, len(commands)) for vector in np.linalg.solve(system, right).T)
    return (result[0], result[-1]), mean(conditional_entropy)


def log_protected(panel, family, law, seed, explorer, count):
    controller = live.live.DeadlineController(explorer)

    def gather(trials, _cap):
        evidence, unchanged = [], True
        for _ in range(count):
            explorer.requested.clear()
            sample = trials.sample(controller, 'decision_directed_scout')
            if sample is None:
                break
            trial, _ = sample
            observed = [command for _, command, _ in trial.trace]
            requested = explorer.requested
            unchanged &= observed[:len(requested)] == requested and all(
                action == explorer.fallback for action in observed[len(requested):])
            evidence.append(sample)
        return live.live.histories(evidence), tuple(item[2] for item in trials.receipts), unchanged

    logged, _ = protected(panel, family, law, seed, count, gather)
    return logged


def evaluate(case):
    (family, law), draw = case
    seed = f'{NAMESPACE}:{family}:{draw}'
    panel = base.disclosed
    scout = credit.ordinary.credit.protected_scout
    (archive, commands, fallback, horizon, _, _), _ = scout(
        panel, (family, 'stationary', draw), f'{seed}:archive', count=48, with_witness=False)
    geometry = live.select_layout(archive, commands, fallback)
    if geometry is None:
        return [dict(family=family, law=law, draw=draw, arm=arm, count=count, identified=False)
                for arm, count in product(ARMS, BUDGETS)]
    weights, _ = credit.fit(archive, geometry, commands, horizon)
    incumbent = live.Policy(geometry, weights[0], commands, fallback)
    floor, width = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    cache = {}
    rows = []

    def score(policy):
        weights = policy.weights.tobytes(), policy.geometry.fields, tuple(policy.geometry.tags)
        if weights not in cache:
            (values,), _ = credit.ordinary.gather(panel, family, law, f'{seed}:assessment', (policy,), base.ASSESS,
                                                  'decision_directed_assessment')
            cache[weights] = (mean(values) - floor) / width, min(values) < floor
        return cache[weights]

    for arm in ARMS:
        explorer = Explorer(incumbent, arm, f'{seed}:action-assignments')
        current, charges, unchanged = log_protected(panel, family, law, f'{seed}:logged', explorer, BUDGETS[-1])
        if len(current) != BUDGETS[-1]:
            raise ValueError('logging must complete all assigned protected resets')
        for count in BUDGETS:
            history = current[:count]
            layout = live.select_layout(history, commands, fallback) if unchanged else None
            aligned = layout is not None and layout.fields == geometry.fields and tuple(layout.tags) == tuple(geometry.tags)
            result = fit(history, layout, explorer, horizon, anchor=incumbent.weights if aligned else None) if layout else None
            if result is None:
                rows.append(dict(family=family, law=law, draw=draw, arm=arm, count=count, identified=False,
                                 charge=sum(charges[:count]), selected_gain=score(incumbent)[0]))
                continue
            fitted, entropy = result
            candidates = (incumbent, *(live.Policy(layout, value, commands, fallback) for value in fitted))
            payouts, screen_charge = protected(panel, family, law, f'{seed}:screen', base.SCREEN,
                                              lambda trials, _: base.screen(trials, candidates, f'{seed}:screen-order'))
            qualifying = [choice for choice in (1, 2) if min(payouts[choice]) >= mean(payouts[0]) + base.MARGIN * (1. - floor)]
            selected = max(qualifying, key=lambda choice: (mean(payouts[choice]), -choice), default=0)
            assessment = tuple(score(policy) for policy in candidates)
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, count=count, identified=True, aligned=aligned,
                             entropy=entropy, selected=base.ARMS[selected], incumbent=assessment[0][0],
                             cold=assessment[1][0], anchored=assessment[2][0], selected_gain=assessment[selected][0],
                             charge=sum(charges[:count]) + screen_charge, raw_loss=any(item[1] for item in assessment)))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = product(CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
