"""Separate terminal credit estimation from the frozen controller's public features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import history_return_contrast_development as model
from wide_transfer import history_return_live_development as live
from wide_transfer import repeated_history_assignment_development as assignment
from wide_transfer import repeated_history_transfer_external as panel
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


TERMINAL, TEACHER = ARMS = 'terminal_returns', 'public_teacher_labels'
BUDGETS = 24, 72
SCOUT, RIDGE = 6, .015
NAMESPACE = 'disclosed-history-representation-and-credit'


def teach(episodes, commands, task, law, horizon):
    features = model.public_features(episodes)
    labels = {command: index for index, command in enumerate(commands)}
    witness = panel.template.PublicPolicy(task, law)
    decisions, annotated = [], []
    for observations, pressed, _ in episodes:
        memory = witness.start(observations[0])
        traces = features.zero
        for age, command in enumerate(pressed):
            word = features.word(observations[age])
            if command in labels:
                decisions.append(features.features(word, traces, model.HISTORY))
                annotated.append(labels[witness.action(memory, horizon - age)])
            traces = features.update(traces, word)
            if age + 1 < len(pressed):
                memory = witness.advance(memory, command, observations[age + 1])
    indices = np.asarray(annotated)
    counts = np.bincount(indices, minlength=len(commands))
    frequency_weight = np.sqrt(np.minimum(6., len(indices) / (len(commands) * counts[indices])))
    inputs = np.asarray(decisions) * frequency_weight[:, None]
    outputs = np.eye(len(commands))[indices] * frequency_weight[:, None]
    gram = inputs.T @ inputs + RIDGE * np.eye(inputs.shape[1])
    return features, np.linalg.solve(gram, inputs.T @ outputs), 1. - counts[labels[KEEP]] / len(indices)


def evaluate(identity):
    family, law, draw = identity
    seed = f'{NAMESPACE}:{family}:{draw}'
    survey, commands, charge, scope = model.feedback.gather(panel, family, law, f'{seed}:scout', SCOUT,
        lambda available, fallback: model.feedback.Uniform(available, fallback, f'{seed}:random-scout'))
    continued, remaining, more, invalid = model.feedback.gather(panel, family, law, f'{seed}:collection',
        max(BUDGETS) - SCOUT, lambda available, fallback: assignment.Repeated(available, fallback, f'{seed}:repeated'))
    if scope or invalid or commands != remaining or len(survey) != SCOUT or len(continued) != max(BUDGETS) - SCOUT:
        raise ValueError('require all authenticated fitting histories under the fixed law')
    episodes = survey + continued
    task = panel.TASKS[family]
    horizon = panel.FAMILIES[family].horizon
    rows = []
    for budget in BUDGETS:
        data = episodes[:budget]
        fitted = model.fit_returns(data, commands, model.HISTORY, horizon)
        features, weights, teacher_deviation = teach(data, commands, task, law, horizon)
        for arm, (history, values) in zip(ARMS, (fitted, (features, weights)), strict=True):
            def candidate(_, fallback):
                return live.CheckedPolicy(history, values, commands, fallback, model.HISTORY)

            tested, _, spent, failed = model.feedback.gather(panel, family, law, f'{seed}:assess', model.ASSESS, candidate)
            rows.append(dict(family=family, law=law, draw=draw, fit_resets=budget, arm=arm,
                             total_source_charge=charge + more, assessment_charge=spent, completed=len(tested),
                             scope=failed, teacher_deviation=teacher_deviation,
                             gain=mean(raw for _, _, raw in tested) if len(tested) == model.ASSESS else None))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, default=2278600)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    roster = product(panel.NOMINATIONS, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for group in workers.map(evaluate, roster) for row in group])
