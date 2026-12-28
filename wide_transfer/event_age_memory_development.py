"""Compare persistent reading ages with decaying history on fresh disclosed draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import adaptive_evidence_transfer_external as panel
from wide_transfer import reference_through_unknown_development as continuation


history, model = continuation.history, continuation.model
STREAM, EVENT_AGE = 'decaying_stream_features', 'persistent_reading_ages'
NAMESPACE = 'disclosed-event-age-memory'


class EventAges(history.StreamHistory):
    """Track the last onset and the count of each retained public reading."""

    def __init__(self, episodes, commands, horizon, mode, vocabulary=None):
        super().__init__(episodes, commands, horizon, mode, vocabulary)
        self.horizon = horizon

    def start(self, observation):
        state = super().start(observation)
        word = state[0]
        width = self.readings.unknown + 1
        return state, tuple(0 if i == word else -1 for i in range(width)), tuple(int(i == word) for i in range(width))

    def advance(self, previous, command, observation):
        state, seen, counts = previous
        updated = super().advance(state, command, observation)
        word = updated[0]
        if word != state[0] and word != self.readings.unknown:
            seen = (*seen[:word], updated[2], *seen[word+1:])
            counts = (*counts[:word], counts[word]+1, *counts[word+1:])
        return updated, seen, counts

    def features(self, state):
        current, seen, counts = state
        tracked = np.asarray(seen)
        valid = (tracked >= 0).astype(float)
        age = (current[2] - tracked) * valid
        fast = np.minimum(age / max(1., self.horizon / 4.), 1.)
        frequency = np.sqrt(np.minimum(np.asarray(counts) / 8., 1.))
        return np.concatenate((super().features(current), valid, age / self.horizon, fast, frequency))


class ExpandedAgeActor(history.Policy):
    def action(self, state, _remaining, abort=False):
        if abort or state[0][0] == self.representation.readings.unknown:
            return self.fallback
        return self.commands[int(np.argmax(self.representation.features(state) @ self.weights))]


class UseReferenceOnUnknown(continuation.CheckedContinuation):
    def action(self, state, remaining, abort=False):
        learned, baseline = state
        if abort:
            return self.fallback
        word = learned[0][0] if isinstance(self.candidate, ExpandedAgeActor) else learned[0]
        if word == self.candidate.representation.readings.unknown:
            self.counts['unknown_actions'] += 1
            return self.reference.action(baseline, remaining)
        return self.candidate.action(learned, remaining)


def evaluate(identity):
    family, law, draw = identity
    seed, episodes, commands, total_charge = history.collection(identity, NAMESPACE, design=panel)
    tasks, families = panel.catalogue()
    task, horizon = tasks.TASKS[family], families[family].horizon
    rows = []
    for budget, method in product(history.diagnostic.BUDGETS, (STREAM, EVENT_AGE)):
        data = episodes[:budget]
        features = EventAges if method == EVENT_AGE else history.StreamHistory
        actor_type = ExpandedAgeActor if method == EVENT_AGE else history.Policy
        fitted, coefficients = history.fit(data, commands, task, law, horizon, history.STREAM, representation=features)
        for evidence, weights in zip((history.TERMINAL, history.TEACHER), coefficients, strict=True):
            counts = dict(unknown_actions=0)

            def candidate(_, fallback):
                return UseReferenceOnUnknown(actor_type(fitted, weights, commands, fallback), continuation.reference(task),
                                             continuation.CONTINUE, counts)

            trials, _, spent, scope = model.feedback.gather(panel, family, law, f'{seed}:assessment', model.ASSESS,
                                                            candidate)
            rows.append(dict(family=family, law=law, draw=draw, resets=budget, representation=method,
                             evidence=evidence, vocabulary=len(fitted.readings.labels),
                             charged_fitting=sum(len(actions) + 1 for _, actions, _ in data),
                             total_source_charge=total_charge, assessment_charge=spent, scope=scope,
                             assess_resets=len(trials), unknown_actions=counts['unknown_actions'],
                             gain=mean(value for _, _, value in trials) if len(trials) == model.ASSESS else None))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    panel.authenticate_learner()
    roster = ((family, law, draw) for family, nominated in panel.NOMINATIONS.items()
              for law in ('stationary', nominated) for draw in range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for group in workers.map(evaluate, roster) for row in group])
