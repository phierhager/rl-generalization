"""Concentrate terminal credit on public cues with independently agreeing action effects."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import history_return_contrast_development as model
from wide_transfer import history_return_live_development as live
from wide_transfer import retained_reading_assignment_development as prior
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


FULL, LEARNED, TEACHER = ARMS = 'shared_return_regression', 'inferred_cues', 'teacher_cues'
BUDGETS, MAX_CUES = (24, 72), 2
NAMESPACE = 'disclosed-cue-localized-terminal-credit'
PACKET, LOAD = prior.disclosed.catalogue()[0].PACKET, prior.disclosed.catalogue()[0].LOAD
FAMILIES = PACKET, LOAD, model.design.task_catalogue()[0].FORECAST


class CuePolicy(live.CheckedPolicy):
    def __init__(self, features, weights, commands, fallback, mode, active):
        super().__init__(features, weights, commands, fallback, mode)
        self.active = frozenset(features.word(word) for word in active)

    def action(self, state, remaining, abort=False):
        code, _ = state
        if code not in self.active and code != self.features.unknown and not abort:
            return KEEP
        return super().action(state, remaining, abort)


def inferred_cues(data, commands):
    vocabulary = model.public_features(data).labels
    action = {command: index for index, command in enumerate(commands)}
    codes = np.eye(len(commands)) - 1. / len(commands)
    effects = np.zeros((len(data), len(vocabulary), len(commands)))
    payouts = np.empty(len(data))
    for row, (words, pressed, payout) in enumerate(data):
        payouts[row] = payout
        for word, command in zip(words[:len(pressed)], pressed, strict=True):
            if word in vocabulary and command in action:
                effects[row, vocabulary[word]] += codes[action[command]]
    split = len(data) // 2
    gradients = []
    for fold in (slice(None, split), slice(split, None)):
        observed, rewards = effects[fold], payouts[fold]
        centered = observed - observed.mean(axis=0)
        energy = np.sqrt((centered ** 2).sum(axis=0))
        covariance = np.einsum('ijk,i->jk', centered, rewards - rewards.mean())
        gradients.append(np.divide(covariance, energy, where=energy > 0., out=np.zeros_like(covariance)))
    agreement = (gradients[0] * gradients[1]).sum(axis=1)
    chosen = sorted((word for word in vocabulary if agreement[vocabulary[word]] > 0.),
                    key=lambda word: -agreement[vocabulary[word]])[:MAX_CUES]
    return frozenset(chosen)


def teacher_cues(panel, family, law, data):
    teacher = panel.template.PublicPolicy(panel.TASKS[family], law)
    occurrences, choices = Counter(), Counter()
    horizon = panel.FAMILIES[family].horizon
    for observations, pressed, _ in data:
        context = teacher.start(observations[0])
        for age, command in enumerate(pressed):
            word = observations[age]
            occurrences[word] += 1
            choices[word] += teacher.action(context, horizon - age) != KEEP
            if age + 1 < len(pressed):
                context = teacher.advance(context, command, observations[age + 1])
    return frozenset(word for word, count in occurrences.items() if 2 * choices[word] >= count)


def collect(panel, identity, seed):
    family, law, _ = identity
    gather = model.feedback.gather
    scout, commands, charge, scope = gather(panel, family, law, f'{seed}:scout', live.SCOUT,
        lambda available, fallback: model.feedback.Uniform(available, fallback, f'{seed}:uniform'))
    repeated, remaining, spent, invalid = gather(panel, family, law, f'{seed}:repeated', max(BUDGETS) - live.SCOUT,
        lambda available, fallback: prior.assignment.Repeated(available, fallback, f'{seed}:assigned'))
    if scope or invalid or commands != remaining or len(scout) != live.SCOUT or len(repeated) != max(BUDGETS) - live.SCOUT:
        raise ValueError('all shared fitting data must use authenticated protected returns')
    return scout + repeated, commands, charge + spent


def evaluate(identity):
    family, law, draw = identity
    panel = prior.PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    history, commands, charge = collect(panel, identity, seed)
    horizon = panel.FAMILIES[family].horizon
    results = []
    for budget in BUDGETS:
        data = history[:budget]
        observed = frozenset(model.public_features(data).labels)
        cue_sets = observed, inferred_cues(data, commands), teacher_cues(panel, family, law, data)
        for arm, cues in zip(ARMS, cue_sets, strict=True):
            fitting = data
            if arm != FULL:
                fitting = [(words, tuple(action if word in cues else None for word, action in
                                         zip(words[:len(pressed)], pressed, strict=True)), payoff)
                           for words, pressed, payoff in data]
            features, weights = model.fit_returns(fitting, commands, model.HISTORY, horizon)

            def candidate(_, fallback):
                return CuePolicy(features, weights, commands, fallback, model.HISTORY, cues)

            assessed, _, spent, failed = model.feedback.gather(panel, family, law, f'{seed}:assessment',
                                                               model.ASSESS, candidate)
            results.append(dict(family=family, law=law, draw=draw, arm=arm, cues=sorted(cues),
                                fit_resets=budget, completed=len(assessed), scope=failed,
                                fitting_source_charge=charge, assessment_charge=spent,
                                gain=mean(raw for _, _, raw in assessed) if len(assessed) == model.ASSESS else None))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, default=2279220)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=2)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = product(FAMILIES, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for outcomes in workers.map(evaluate, roster) for row in outcomes])
