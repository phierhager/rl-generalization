"""Compare frequency and repeated event onsets at the same vocabulary size."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import reference_through_unknown_development as continuation
from wide_transfer.scope_monitor_tasks import KEEP


FREQUENT, ONSETS = ARMS = 'frequent_readings', 'repeated_onset_readings'
NAMESPACE = 'disclosed-repeated-onset-vocabulary'
history, panel, model = continuation.history, continuation.panel, continuation.model


def onsets(episodes):
    frequent, entered = Counter(), Counter()
    for words, actions, _ in episodes:
        trajectory = words[:len(actions)]
        frequent.update(trajectory)
        qualified = {}
        previous, dwell = trajectory[0], 1
        for word in trajectory[1:]:
            if word == previous:
                dwell += 1
                continue
            if dwell >= 2:
                qualified[word] = None
            previous, dwell = word, 1
        entered.update(tuple(qualified))
    priority = [word for word, count in entered.most_common(history.WIDE_LIMIT // 2) if count >= 2]
    ranked = [word for word, _ in frequent.most_common(history.WIDE_LIMIT)]
    return tuple(dict.fromkeys(priority + ranked))[:history.WIDE_LIMIT]


def teacher_support(checked, witness, horizon, vocabulary):
    supported, count = 0, 0
    for observations, actions, _ in checked:
        state = witness.start(observations[0])
        for age, action in enumerate(actions):
            if witness.action(state, horizon-age) != KEEP:
                count += 1
                supported += observations[age] in vocabulary
            if age + 1 < len(actions):
                state = witness.advance(state, action, observations[age+1])
    return supported, count


def evaluate(identity):
    family, law, draw = identity
    seed, episodes, commands, charge = history.collection(identity, NAMESPACE)
    task, horizon = panel.TASKS[family], panel.FAMILIES[family].horizon
    checked, tested_commands, check_charge, invalid = model.feedback.gather(panel, family, law, f'{seed}:opportunity',
        model.ASSESS, lambda moves, fallback: model.feedback.Uniform(moves, fallback, f'{seed}:opportunity-actions'))
    if invalid or tested_commands != commands or len(checked) != model.ASSESS:
        raise ValueError('require common independent protected opportunity evidence')
    rows = []
    for arm, vocabulary in ((FREQUENT, None), (ONSETS, onsets(episodes))):
        fitted, coefficients = history.fit(episodes, commands, task, law, horizon, history.STREAM, vocabulary)
        supported, opportunities = teacher_support(checked, panel.template.PublicPolicy(task, law), horizon,
                                                  fitted.readings.labels)
        for evidence, weights in zip((history.TERMINAL, history.TEACHER), coefficients, strict=True):
            counts = dict(unknown_actions=0, resumptions=0)

            def candidate(_, fallback):
                policy = history.Policy(fitted, weights, commands, fallback)
                return continuation.CheckedContinuation(policy, panel.template.PublicPolicy(task, None),
                                                        continuation.CONTINUE, counts)

            trials, _, spent, scope = model.feedback.gather(panel, family, law, f'{seed}:assessment', model.ASSESS,
                                                            candidate)
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, evidence=evidence,
                             vocabulary=len(fitted.readings.labels), supported_opportunities=supported,
                             teacher_opportunities=opportunities, fitting_charge=charge, check_charge=check_charge,
                             assessment_charge=spent, assessed=len(trials), scope=scope,
                             gain=mean(payout for _, _, payout in trials) if len(trials) == model.ASSESS else None,
                             **counts))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = ((family, law, draw) for family in history.FAMILIES for law in ('stationary', panel.NOMINATIONS[family])
              for draw in range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for group in workers.map(evaluate, roster) for row in group])
