"""Measure protected pair repair starting from a policy fitted to terminal returns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import protected_pair_veto_development as veto
from wide_transfer import public_history_support_frontier as support


NAMESPACE = 'disclosed-learned-protected-pair-veto'
panel, history, event, model = support.panel, support.history, support.event, support.model


def evaluate(identity):
    family, law, draw = identity
    tasks, families = panel.catalogue()
    task, horizon = tasks.TASKS[family], families[family].horizon
    seed, evidence, commands, cost = history.collection(identity, NAMESPACE, design=panel)
    features, weights, _ = history.fit_terminal(evidence, commands, horizon, history.STREAM, representation=event.EventAges)
    counts = support.support(evidence)

    def make(fallback, reference):
        fitted = event.ExpandedAgeActor(features, weights, commands, fallback)
        return support.SupportedPolicy(fitted, reference, counts, None)

    def protected_offer(available, fallback):
        if available != commands:
            raise ValueError('the independent comparison requires the fitting command catalogue')
        return make(fallback, event.continuation.reference(task))

    neutral, _, sampling, failed = model.feedback.gather(panel, family, law, f'{seed}:neutral-opportunity',
                                                       model.ASSESS, protected_offer)
    if failed or len(neutral) != model.ASSESS:
        raise ValueError('measure the full learned candidate in scope before comparing repair')
    opportunity = mean(payout for _, _, payout in neutral)
    flagged, ambiguous, losses, discovery = veto.identify(family, law, seed)

    def fitted_candidate(world, _law):
        return make(world.interface.fallback, panel.reference(world))

    with patch.object(veto.panel, 'witness', fitted_candidate):
        return [dict(family=family, law=law, draw=draw, arm=arm, neutral_gain=opportunity, neutral_charge=sampling,
                     fitting_charge=cost, flagged_pairs=len(flagged), unclear_scope=ambiguous,
                     discovery_losses=losses, discovery_charge=discovery,
                     **veto.validate(family, law, seed, arm, flagged, ambiguous)) for arm in veto.ARMS]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    panel.authenticate_learner()
    cases = product(panel.NOMINATIONS, veto.LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for arms in pool.map(evaluate, cases) for row in arms])
