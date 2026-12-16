"""Check continued reference actions at unfamiliar public readings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer import stream_history_development as history


STOP, CONTINUE = ARMS = 'retreat_on_unknown', 'reference_through_unknown'
NAMESPACE = 'disclosed-reference-through-unknown'
panel, model = history.panel, history.model


def reference(task):
    return Reference(panel.template.PublicPolicy(task, None), model.unwrap)


class CheckedContinuation:
    guards, table = {}, {}

    def __init__(self, candidate, reference, arm, counts):
        self.candidate, self.reference, self.arm = candidate, reference, arm
        self.representation, self.fallback = self, candidate.fallback
        self.counts = counts

    def start(self, observation):
        self.previous_unknown = False
        return self.candidate.representation.start(observation), self.reference.representation.start(observation)

    def advance(self, state, action, observation):
        learned, baseline = state
        return (self.candidate.representation.advance(learned, action, observation),
                self.reference.representation.advance(baseline, action, observation))

    def action(self, state, remaining, abort=False):
        learned, baseline = state
        unknown = learned[0] == self.candidate.representation.readings.unknown
        if abort:
            return self.fallback
        if unknown:
            self.counts['unknown_actions'] += 1
            self.previous_unknown = True
            if self.arm == CONTINUE:
                return self.reference.action(baseline, remaining)
        elif self.previous_unknown:
            self.counts['resumptions'] += 1
            self.previous_unknown = False
        return self.candidate.action(learned, remaining)


def evaluate(identity):
    family, law, draw = identity
    seed, episodes, commands, charge = history.collection(identity, NAMESPACE)
    horizon, task = panel.FAMILIES[family].horizon, panel.TASKS[family]
    full_length = max(len(actions) for _, actions, _ in episodes)
    fitted, coefficients = history.fit(episodes, commands, task, law, horizon, history.STREAM)
    rows = []
    for evidence, weights in zip((history.TERMINAL, history.TEACHER), coefficients, strict=True):
        for arm in ARMS:
            counts = dict(unknown_actions=0, resumptions=0)

            def candidate(_, fallback):
                controller = history.Policy(fitted, weights, commands, fallback)
                return CheckedContinuation(controller, reference(task), arm, counts)

            tested, _, spent, scope = model.feedback.gather(panel, family, law, f'{seed}:assessment', model.ASSESS,
                                                            candidate)
            rows.append(dict(family=family, law=law, draw=draw, evidence=evidence, arm=arm,
                             fitting_charge=charge, assessment_charge=spent, assessed=len(tested), scope=scope,
                             early_retreat=sum(len(actions) < full_length for _, actions, _ in tested),
                             gain=mean(payout for _, _, payout in tested) if len(tested) == model.ASSESS else None,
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
