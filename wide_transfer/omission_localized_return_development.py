"""Discover consequential public readings with matched protected omissions."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import event_age_memory_development as event
from wide_transfer import event_vocabulary_development as vocabulary
from wide_transfer.scope_monitor_tasks import KEEP


FULL, LOCALIZED = ARMS = 'ordinary_terminal_fit', 'omit_and_localize'
NAMESPACE = 'disclosed-omission-localized-return'
FIT, CHECK, MAX_READINGS = 72, 4, 4
MIN_GAIN, MIN_EFFECT = .05, .08
panel, history, model = event.panel, event.history, event.model


def rare_recurrent(scout):
    recurrence, visits = Counter(), Counter()
    for words, actions, _ in scout:
        observed = words[:len(actions)]
        visits.update(observed)
        recurrence.update(tuple(dict.fromkeys(observed)))
    limit = visits.total() / 8.
    eligible = [word for word, count in visits.items() if recurrence[word] >= 5 and count <= limit]
    return tuple(sorted(eligible, key=lambda word: (-recurrence[word], visits[word]))[:MAX_READINGS])


class SelectiveAssignment(history.assignment.Repeated):
    def __init__(self, moves, fallback, seed, words, omit):
        super().__init__(moves, fallback, seed)
        self.words, self.omit = words, omit

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        if KEEP in self.commands and (context[0] in self.words) == self.omit:
            return KEEP
        return super().action(context, remaining)


class ScopedEventPolicy(event.UseReferenceOnUnknown):
    def __init__(self, policy, reference, counts, supported):
        super().__init__(policy, reference, event.continuation.CONTINUE, counts)
        labels = policy.representation.readings.labels
        self.supported = None if supported is None else frozenset(labels[word] for word in supported if word in labels)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        learned, baseline = state
        if self.supported is not None and learned[0][0] not in self.supported:
            self.counts['unknown_actions'] += 1
            return self.reference.action(baseline, remaining)
        return super().action(state, remaining)


def evaluate(identity, *, evidence=None):
    family, law, draw = identity
    tasks, families = panel.catalogue()
    task, horizon = tasks.TASKS[family], families[family].horizon
    seed = f'{NAMESPACE}:{family}:{draw}'

    def gather(label, count, actor):
        data, moves, charge, scope = model.feedback.gather(panel, family, law, f'{seed}:{label}', count, actor)
        if scope or len(data) != count:
            raise ValueError('require a complete common protected experiment')
        return data, moves, charge

    scout, commands, scout_charge = gather('scout', history.live.SCOUT,
        lambda moves, fallback: model.feedback.Uniform(moves, fallback, f'{seed}:scout-actions'))
    tested, assessment_moves, assess_charge = gather('opportunity-check', model.ASSESS,
        lambda moves, fallback: model.feedback.Uniform(moves, fallback, f'{seed}:opportunity-actions'))
    candidates = rare_recurrent(scout)
    if commands != assessment_moves or KEEP not in commands:
        raise ValueError('require the common protected reference and action catalogue')

    def collect(label, count, *, words=None, omit=False):
        stream = f'{seed}:{label}:assignments'

        def actor(moves, fallback):
            if words is None:
                return history.assignment.Repeated(moves, fallback, stream)
            return SelectiveAssignment(moves, fallback, stream, words, omit)

        data, catalogue, charge = gather(label, count, actor)
        if catalogue != commands:
            raise ValueError('preserve the protected command catalogue')
        return data, charge

    rows = []
    for arm in ARMS:
        experimented, screening, retained = [], 0, None
        if arm == LOCALIZED and candidates:
            ordinary, screening = collect('ordinary-screen', CHECK)
            experimented.extend(ordinary)
            level = mean(value for _, _, value in ordinary)
            choices = []
            for index, word in enumerate(candidates):
                omitted, cost = collect(f'omission-{index}', CHECK, words={word}, omit=True)
                experimented.extend(omitted)
                screening += cost
                if level >= MIN_GAIN and level - mean(value for _, _, value in omitted) >= MIN_EFFECT:
                    choices.append(word)
            if choices:
                retained = frozenset(choices)

        remaining = FIT - len(scout) - len(experimented)
        if arm == LOCALIZED and evidence is not None:
            evidence.update(scout=scout, commands=commands, retained=retained, remaining=remaining,
                            charged=scout_charge+screening)
        followup, followup_charge = collect('fit', remaining, words=retained)
        data = followup if retained is not None else scout + experimented + followup
        features, coefficients, _ = history.fit_terminal(data, commands, horizon, history.STREAM,
                                                        representation=event.EventAges, supported=retained)
        counts = dict(unknown_actions=0)

        def candidate(_, fallback):
            policy = event.ExpandedAgeActor(features, coefficients, commands, fallback)
            return ScopedEventPolicy(policy, event.continuation.reference(task), counts, retained)

        results, _, assessment = gather('assessment', model.ASSESS, candidate)
        labelled = features.readings.labels if retained is None else set(features.readings.labels) & retained
        witness = panel.template.PublicPolicy(task, law)
        supported, opportunities = vocabulary.teacher_support(tested, witness, horizon, labelled)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, candidate_readings=len(candidates),
                         retained_readings=len(retained or ()), scored_fit=len(data),
                         screened_resets=len(experimented), fitting_charge=scout_charge+screening+followup_charge,
                         screening_charge=screening, assessment_charge=assessment, opportunity_charge=assess_charge,
                         teacher_opportunities=opportunities, supported_opportunities=supported,
                         gain=mean(value for _, _, value in results), **counts))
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
