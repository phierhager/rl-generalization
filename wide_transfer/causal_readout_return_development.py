"""Test whether checked numeric readout factors help learn terminal credit."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations, product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import command_readout_evidence_development as discovery
from wide_transfer import history_return_contrast_development as returns
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.first_disagreement_comparison import protected


RAW, PACKED, LABELS = ARMS = 'categorical_terminal_credit', 'factored_terminal_credit', 'factored_witness_labels'
FIT, ASSESS = 72, 24
NAMESPACE = 'engineering-causal-readout-terminal-credit'
LAWS = 'stationary', 'dynamics', 'observation'
DRAWS = range(2300988, 2300996)


def radix_of(scale):
    for radix in range(min(scale, 32), 1, -1):
        rest, digits = scale, 0
        while rest > 1 and rest % radix == 0:
            rest //= radix
            digits += 1
        if rest == 1:
            return radix, digits
    return scale, int(scale > 1)


class Geometry:
    def __init__(self, fields, observations=(), *, tags=None):
        self.fields = tuple(sorted(fields, key=lambda field: field[1]))
        self.inner = self.fields[0][1]
        self.block = self.fields[-1][0] * self.fields[-1][1]
        self.radix, self.count = radix_of(self.inner)
        if tags is None:
            tags = sorted({self.separate(word)[0] for word in observations})
        self.tags = {label: index for index, label in enumerate(tags)}
        self.groups = np.eye(len(self.tags))
        self.echoes = tuple(np.eye(width) for width, _, _ in self.fields)

    def separate(self, word):
        digits = tuple((word // step - rotation) % width for width, step, rotation in self.fields)
        residual = word - sum(step * digit for (_, step, _), digit in zip(self.fields, digits, strict=True))
        return residual // self.block, residual % self.inner, digits

    def residual_axes(self, remainder):
        axes = []
        for _ in range(self.count):
            remainder, digit = divmod(remainder, self.radix)
            axes.append(2. * digit / (self.radix - 1) - 1.)
        return axes

    def features(self, word):
        if type(word) is not int or word < 0:
            return None
        tag, remainder, digits = self.separate(word)
        if tag not in self.tags:
            return None
        axes = self.residual_axes(remainder)
        group = self.groups[self.tags[tag]]
        echo = np.concatenate(tuple(matrix[digit] for matrix, digit in zip(self.echoes, digits, strict=True)))
        interactions = [left * right for left, right in combinations(axes, 2)]
        return np.concatenate(([1., *axes, *(x * x for x in axes), *interactions], group, echo,
                               np.outer(group, axes).ravel(), np.outer(echo, axes).ravel()))


class FactoredPolicy:
    guards, table = {}, {}

    def __init__(self, geometry, weights, commands, fallback):
        self.geometry, self.weights, self.commands, self.fallback = geometry, weights, commands, fallback
        self.representation = self

    def start(self, observation):
        return returns.unwrap(observation)

    def advance(self, _state, _command, observation):
        return self.start(observation)

    def action(self, state, _remaining, abort=False):
        context = None if abort else self.geometry.features(state)
        return self.fallback if context is None else self.commands[int(np.argmax(context @ self.weights))]


def protected_scout(panel, identity, seed, *, count=FIT, with_witness=True):
    family, law, _ = identity

    def capture(trials, capability):
        fallback = trials.world.interface.fallback
        commands = tuple(sorted(set(capability.allowed_commands) - {fallback}))
        scout = DeadlineController(returns.feedback.Uniform(commands, fallback, f'{seed}:uniform'))
        observed = [(*returns.feedback.evidence.words_and_commands(trial, include_terminal=True), payoff)
                    for trial, payoff in trials.gather(scout, count, 'factored_credit_uniform')]
        witness = panel.witness(trials.world, law) if with_witness else None
        return observed, commands, fallback, trials.span - 1, witness, tuple(row[2] for row in trials.receipts)

    return protected(panel, family, law, f'{seed}:source', count, capture)


def geometry_from(fields, observations):
    selected = sorted(((int(row['pulse_widths']), int(row['pulse_divisors']), int(row['pulse_phases']))
                       for row in fields if row['pulse_fields'] == 1), key=lambda field: field[1])
    if not selected or any(high[1] % (low[0] * low[1]) for low, high in zip(selected[:-1], selected[1:], strict=True)):
        return None
    geometry = Geometry(selected, observations)
    return geometry if len(geometry.tags) <= 64 else None


def fit_factored(histories, geometry, witness, commands, horizon):
    indices = {command: i for i, command in enumerate(commands)}
    one_hot = np.eye(len(commands))
    contrasts = one_hot - 1. / len(commands)
    contexts, labels, rows, payouts = [], [], [], []
    for observed, played, payout in histories:
        state = witness.representation.start(observed[0]) if witness is not None else None
        features, weights = [], []
        for age, command in enumerate(played):
            actual = geometry.features(observed[age])
            if actual is not None and command in indices:
                features.append(actual)
                weights.append(contrasts[indices[command]])
                if witness is not None:
                    preferred = witness.action(state, horizon - age)
                    if preferred in indices:
                        contexts.append(actual)
                        labels.append(one_hot[indices[preferred]])
            if witness is not None:
                state = witness.representation.advance(state, command, observed[age + 1])
        rows.append((np.asarray(features).T @ np.asarray(weights) / horizon).ravel())
        payouts.append(payout)

    designs, response = np.asarray(rows), np.asarray(payouts)
    designs -= designs.mean(axis=0)
    response -= response.mean()
    fit = designs.T @ np.linalg.solve(designs @ designs.T + returns.PENALTY * np.eye(len(designs)), response)
    if witness is None:
        return fit.reshape(-1, len(commands)), None
    public, target = np.asarray(contexts), np.asarray(labels)
    supervised = np.linalg.solve(public.T @ public + returns.PENALTY * np.eye(public.shape[1]), public.T @ target)
    return fit.reshape(-1, len(commands)), supervised


def compare(identity, *, sweep=False):
    family, law, draw = identity
    panel = discovery.FAMILIES[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    layout = tuple(discovery.compare(identity))
    causal_charge = layout[0]['charge'] + sum(row['pulse_charge'] for row in layout)
    (history, commands, fallback, horizon, witness, lengths), training_charge = protected_scout(panel, identity, seed)
    floor, ceiling = panel.FAMILIES[family].baseline, panel.ceiling(family, law)
    for count in (24, 48, FIT) if sweep else (FIT,):
        histories = history[:count]
        observed = Counter((word, action) for words, actions, _ in histories
                           for word, action in zip(words[:len(actions)], actions, strict=True) if action in commands)
        seen = {word for word, _ in observed}
        geometry = geometry_from(layout, seen)
        public, baseline = returns.fit_returns(histories, commands, returns.HISTORY, horizon)
        raw = returns.HistoryPolicy(public, baseline, commands, fallback, returns.HISTORY)
        if geometry is not None:
            outcome, supervised = fit_factored(histories, geometry, witness, commands, horizon)
            packed = FactoredPolicy(geometry, outcome, commands, fallback)
            labeled = FactoredPolicy(geometry, supervised, commands, fallback)
        else:
            packed = labeled = raw

        for arm, policy in zip(ARMS, (raw, packed, labeled), strict=True):
            controller = DeadlineController(policy)
            completed, assessed = protected(panel, family, law, f'{seed}:assessment', ASSESS,
                                            lambda trials, _: trials.gather(controller, ASSESS, 'fresh_credit_check'))
            paid = [payoff for _, payoff in completed]
            result = dict(family=family, law=law, draw=draw, arm=arm, factored=geometry is not None,
                          causal_charge=causal_charge, training_charge=training_charge, assessment_charge=assessed,
                          gain=(mean(paid) - floor) / (ceiling - floor), raw_loss=min(paid) < floor,
                          verified_fields=len(geometry.fields) if geometry is not None else 0,
                          used_features=len(geometry.features(min(seen))) if geometry is not None else None)
            if sweep:
                counts = Counter()
                for trial, _ in completed:
                    words, actions = returns.feedback.evidence.words_and_commands(trial, include_terminal=True)
                    pairs = [(word, action) for word, action in zip(words[:len(actions)], actions, strict=True) if action in commands]
                    missing = sum(pair not in observed for pair in pairs)
                    counts.update(assessed_requests=len(pairs), unseen_requests=missing, paths_with_unseen=int(missing > 0))
                result.update(fit_resets=count, used_training_charge=sum(lengths[:count]),
                              **{key: counts[key] for key in ('assessed_requests', 'unseen_requests', 'paths_with_unseen')})
            yield result


def case(identity, *, sweep):
    return list(compare(identity, sweep=sweep))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    cli.add_argument('--budget-sweep', action='store_true')
    args = cli.parse_args()
    frames = product(discovery.FAMILIES, LAWS, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for result in pool.map(partial(case, sweep=args.budget_sweep), frames) for row in result])
