"""Identify complete-return effects at the first public support disagreement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import public_history_support_frontier as support


NAMESPACE = 'disclosed-first-unsupported-decision'
MODES = ((False, False), (True, False), (False, True), (True, True))
panel, history, model, event = support.panel, support.history, support.model, support.event


class BranchPolicy(support.SupportedPolicy):
    def __init__(self, candidate, reference, counts, mode):
        super().__init__(candidate, reference, counts, None)
        self.mode = mode
        self.disagreements = []

    def start(self, observation):
        self.disagreements.append(None)
        return super().start(observation)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        _, baseline, public = context
        desired = super().action(context, remaining)
        reference = self.reference.action(baseline, remaining)
        if desired in (reference, self.fallback):
            return desired
        observed = self.counts[2][support.keys(public, desired)[2]]
        if observed >= support.MIN_RESETS:
            return desired
        first = self.disagreements[-1] is None
        if first:
            self.disagreements[-1] = remaining, observed
        allow_at_first, allow_after = self.mode
        return desired if (allow_at_first if first else allow_after) else reference


def evaluate(identity):
    family, law, draw = identity
    tasks, families = panel.catalogue()
    task, horizon = tasks.TASKS[family], families[family].horizon
    seed, data, commands, fitting = history.collection(identity, NAMESPACE, design=panel)
    features, weights, _ = history.fit_terminal(data, commands, horizon, history.STREAM, representation=event.EventAges)
    counts = support.support(data)
    assessed = []
    for mode in MODES:
        actors = []

        def make(_, fallback):
            candidate = event.ExpandedAgeActor(features, weights, commands, fallback)
            actor = BranchPolicy(candidate, event.continuation.reference(task), counts, mode)
            actors.append(actor)
            return actor

        trials, _, charge, scope = model.feedback.gather(panel, family, law, f'{seed}:branch', model.ASSESS, make)
        actor, = actors
        if scope or len(trials) != model.ASSESS or len(actor.disagreements) != len(trials):
            raise ValueError('require the complete protected assessment at the same task law')
        assessed.append((trials, charge, actor.disagreements))

    guarded, _, exposure = assessed[0]
    for trials, _, trigger in assessed[1:]:
        if trigger != exposure:
            raise ValueError('first disagreements must be reached on the common policy prefix')
        for original, other, decision in zip(guarded, trials, exposure, strict=True):
            if decision is None and original != other:
                raise ValueError('traces without a disagreement must be identical')
            if decision is not None:
                age = horizon - decision[0]
                if original[0][:age+1] != other[0][:age+1] or original[1][:age] != other[1][:age]:
                    raise ValueError('the contrast conditions on observations before the command changes')

    rows = []
    for (first, continue_open), (trials, charge, _trigger) in zip(MODES, assessed, strict=True):
        triggered = [decision for decision in exposure if decision is not None]
        gains = [payout for _, _, payout in trials]
        conditional = [payoff for payoff, decision in zip(gains, exposure, strict=True) if decision is not None]
        rows.append(dict(family=family, law=law, draw=draw, extrapolate_first=first,
                         extrapolate_after=continue_open, gain=mean(gains), assessments=len(trials),
                         triggered=len(triggered), first_zero_support=sum(observed == 0 for _, observed in triggered),
                         first_step=mean(horizon - remaining for remaining, _ in triggered) if triggered else None,
                         conditional_gain=mean(conditional) if conditional else None, fitting_charge=fitting,
                         assessment_charge=charge))
    for row in rows[1:]:
        observed = row['triggered'] / row['assessments']
        predicted = observed * (row['conditional_gain'] - rows[0]['conditional_gain']) if observed else 0.
        if abs(row['gain'] - rows[0]['gain'] - predicted) > 1e-12:
            raise ValueError('the first-disagreement partition must reconstruct total gain')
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
              for law, draw in product(('stationary', nominated), range(args.first_draw, args.first_draw + args.draws)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
