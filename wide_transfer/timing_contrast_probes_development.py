"""Vary protected commands along publicly observed timing directions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, variance

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import event_age_memory_development as event
from wide_transfer.scope_monitor_tasks import KEEP


NAMESPACE = 'disclosed-timing-contrast-probes'
REPEATED, PROJECTED = ARMS = 'repeated_reading_assignment', 'projected_timing_assignment'
panel, history, model = event.panel, event.history, event.model
MIN_OBSERVED = 4


def ages(stamps, age, horizon):
    times = np.asarray(stamps)
    seen = times >= 0
    return np.concatenate((seen, np.where(seen, age - times, 0) / horizon))


def observed_timing(episodes, horizon):
    counts = Counter(word for words, actions, _ in episodes for word in words[:len(actions)])
    readings = {word: index for index, (word, _) in enumerate(counts.most_common(history.WIDE_LIMIT))}
    occurrences = defaultdict(list)
    for words, actions, _ in episodes:
        previous, stamps = None, [-1] * len(readings)
        for age, word in enumerate(words[:len(actions)]):
            if word in readings:
                if word != previous:
                    stamps[readings[word]] = age
                occurrences[word].append(ages(stamps, age, horizon))
            previous = word
    estimates = {}
    for word, visits in occurrences.items():
        if len(visits) >= MIN_OBSERVED:
            block = np.asarray(visits)
            scale = block.std(axis=0)
            columns = np.flatnonzero(scale > 1e-12)
            if columns.size:
                center = block[:, columns].mean(axis=0)
                spread = scale[columns]
                estimates[word] = columns, center, spread, (block[:, columns]-center) / spread
    return readings, estimates


class TimingAssignment:
    guards, table = {}, {}

    def __init__(self, commands, fallback, seed, readings, contexts, horizon):
        self.representation, self.commands, self.fallback = self, commands, fallback
        self.readings, self.contexts, self.horizon = readings, contexts, horizon
        self.random = Random(seed)

    def start(self, observation):
        self.projectors, self.repeats = {}, {}
        word = model.unwrap(observation)
        index = self.readings.get(word)
        stamps = tuple(0 if stamp == index else -1 for stamp in range(len(self.readings)))
        return word, None, 0, stamps

    def advance(self, context, _command, observation):
        previous, _, age, stamps = context
        word = model.unwrap(observation)
        age += 1
        if word != previous and word in self.readings:
            index = self.readings[word]
            stamps = (*stamps[:index], age, *stamps[index+1:])
        return word, previous, age, stamps

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        word, previous, age, stamps = context
        if word not in self.contexts:
            key = word, previous
            if key not in self.repeats:
                self.repeats[key] = self.random.choice(self.commands)
            return self.repeats[key]
        columns, center, spread, scout = self.contexts[word]
        if word not in self.projectors:
            direction = np.asarray([self.random.gauss(0., 1.) for _ in columns])
            quantiles = np.arange(1, len(self.commands)) / len(self.commands)
            cuts = np.quantile(scout @ direction, quantiles)
            self.projectors[word] = direction, cuts, self.random.sample(self.commands, len(self.commands))
        direction, cuts, commands = self.projectors[word]
        timing = (ages(stamps, age, self.horizon)[columns] - center) / spread
        bucket = int(np.searchsorted(cuts, timing @ direction, side='right'))
        return commands[bucket]


def teacher_variation(episodes, task, law, horizon):
    witness = panel.template.PublicPolicy(task, law)
    signs, eligible = [], []
    for words, actions, _ in episodes:
        state = witness.start(words[0])
        score, opportunities = 0, 0
        for age, action in enumerate(actions):
            preferred = witness.action(state, horizon-age)
            if preferred != KEEP:
                opportunities += 1
                score += int(action == preferred) - int(action == KEEP)
            if age + 1 < len(actions):
                state = witness.advance(state, action, words[age+1])
        signs.append(score / max(1, opportunities))
        eligible.append(opportunities)
    return variance(signs), mean(eligible)


def evaluate(identity):
    family, law, draw = identity
    tasks, families = panel.catalogue()
    task, horizon = tasks.TASKS[family], families[family].horizon
    seed = f'{NAMESPACE}:{family}:{draw}'
    scout, commands, scout_charge, failed = model.feedback.gather(panel, family, law, f'{seed}:scout', history.live.SCOUT,
        lambda moves, fallback: model.feedback.Uniform(moves, fallback, f'{seed}:scout-actions'))
    if failed or len(scout) != history.live.SCOUT:
        raise ValueError('require the same complete protected scouting data')
    readings, timing = observed_timing(scout, horizon)
    rows = []
    for arm in ARMS:
        def explorer(moves, fallback):
            stream = f'{seed}:assigned-actions'
            if arm == PROJECTED:
                return TimingAssignment(moves, fallback, stream, readings, timing, horizon)
            return history.assignment.Repeated(moves, fallback, stream)

        budget = max(history.diagnostic.BUDGETS) - len(scout)
        attempts, matching, charge, scope = model.feedback.gather(panel, family, law, f'{seed}:fit', budget, explorer)
        if scope or matching != commands or len(attempts) != budget:
            raise ValueError('both assignments must fit on complete matched reset allowances')
        for count in history.diagnostic.BUDGETS:
            data = (scout + attempts)[:count]
            memory, value, _ = history.fit_terminal(data, commands, horizon, history.STREAM, representation=event.EventAges)
            energy, opportunities = teacher_variation(data, task, law, horizon)
            unknown = dict(unknown_actions=0)

            def candidate(_, fallback):
                policy = event.ExpandedAgeActor(memory, value, commands, fallback)
                return event.UseReferenceOnUnknown(policy, event.continuation.reference(task),
                                                   event.continuation.CONTINUE, unknown)

            tested, _, paid, failed = model.feedback.gather(panel, family, law, f'{seed}:assessment', model.ASSESS,
                                                           candidate)
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, fit_resets=count,
                             fitting_charge=sum(len(pressed) + 1 for _, pressed, _ in data),
                             source_charge=scout_charge+charge, assessed=len(tested), scope=failed,
                             assessment_charge=paid, teacher_contrast_variance=energy, teacher_opportunities=opportunities,
                             probe_readings=len(timing), unknown_actions=unknown['unknown_actions'],
                             gain=mean(value for _, _, value in tested) if len(tested) == model.ASSESS else None))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    panel.authenticate_learner()
    roster = ((family, law, draw) for family, nominated in panel.NOMINATIONS.items()
              for law in ('stationary', nominated) for draw in range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for group in workers.map(evaluate, roster) for row in group])
