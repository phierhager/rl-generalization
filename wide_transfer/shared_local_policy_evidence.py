"""Rank the existing local policy bank using shared compatible trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import protected_history_policy_refinement as study
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.panel import REGIMES


NAMESPACE = 'disclosed-shared-local-policy-evidence'
ORIGINAL_NOMINATE = study.nominate
model = study.model


def matches(actor, observations, commands, horizon):
    if actor.guards:
        raise ValueError('the shared log requires the fixed guard-free local actors')
    context = actor.representation.start(observations[0])
    for age, (pressed, after) in enumerate(zip(commands, observations[1:], strict=True)):
        if actor.action(context, horizon-age) != pressed:
            return False
        context = actor.representation.advance(context, pressed, after)
    return True


def rank(batches, center, horizon):
    policies = [actor for actor, _ in batches]
    memberships, payouts = [], []
    for index, (_, records) in enumerate(batches):
        if len(records) != study.SCREEN:
            raise ValueError('score exactly the common balanced logging mixture')
        for observations, commands, value in records:
            eligible = [matches(actor, observations, commands, horizon) for actor in policies]
            if not eligible[index]:
                raise ValueError('the logged controller failed to reproduce its own complete actions')
            memberships.append(eligible)
            payouts.append(value)
    compatible = np.asarray(memberships, dtype=float)
    mass = compatible.mean(axis=1)
    weighted = (compatible - compatible[:, :1]) / mass[:, None]
    contrasts = (weighted * (np.asarray(payouts) - center)[:, None]).mean(axis=0)
    winner = int(contrasts.argmax())
    source = np.abs(weighted[:, winner])
    effective = source.sum() ** 2 / (source @ source) if source.any() else 0.
    return winner, float(contrasts[winner]), float(compatible.sum(axis=1).mean()), float(effective)


def evaluate(identity):
    family, law, draw = identity
    panel = study.prior.PANELS[family]
    horizon = panel.FAMILIES[family].horizon
    prefix = f'{NAMESPACE}:{family}:{draw}'
    gather = model.feedback.gather
    batches, fitted = {}, {}

    def measured(data, features, weights, commands):
        selected = ORIGINAL_NOMINATE(data, features, weights, commands)
        fitted.update(center=mean(value for _, _, value in data), bank=[None, *selected])
        return selected

    def capture(design, name, condition, stream, count, make):
        if not stream.startswith(f'{prefix}:probe:'):
            return gather(design, name, condition, stream, count, make)
        actors = []

        def remember(commands, fallback):
            controller = make(commands, fallback)
            actors.append(DeadlineController(controller))
            return controller

        records, commands, charge, scope = gather(design, name, condition, stream, count, remember)
        if scope or len(actors) != 1:
            raise ValueError('retain one protected logger per direct comparison')
        index = int(stream.rsplit(':', 1)[1])
        batches[index] = actors[0], records
        return records, commands, charge, scope

    with patch.multiple(study, NAMESPACE=NAMESPACE, nominate=measured), patch.object(model.feedback, 'gather', capture):
        rows = {row['arm']: row for row in study.evaluate(identity)}
    original = rows[study.DIRECT]
    if set(batches) != set(range(len(fitted['bank']))) or original['scope'] or original['gain'] is None:
        raise ValueError('require the complete protected shortlist and independent nominal assessment')
    selected, effect, overlap, effective = rank([batches[index] for index in sorted(batches)], fitted['center'], horizon)
    direct = max(batches, key=lambda index: mean(record[2] for record in batches[index][1]))
    chosen = batches[selected][0].base
    tested, _, charge, scope = gather(panel, family, law, f'{prefix}:assessment', model.ASSESS,
                                     lambda _, _fallback: chosen)
    if scope or len(tested) != model.ASSESS:
        raise ValueError('require an independent protected assessment of the shared winner')
    gain = mean(value for _, _, value in tested)
    if selected == direct and gain != original['gain']:
        raise ValueError('matching selections must reproduce the same policy assessment')
    return dict(family=family, law=law, draw=draw, screened=len(batches), direct_choice=direct, shared_choice=selected,
                mean_compatible=overlap, effective_contrast=effective, estimated_lift=effect,
                direct_gain=original['gain'], shared_gain=gain, fitting_charge=original['fitting_charge'],
                direct_assessment_charge=original['assessment_charge'], shared_assessment_charge=charge)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = product(study.cues.FAMILIES, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, list(workers.map(evaluate, roster)))
