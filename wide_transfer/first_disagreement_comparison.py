"""Measure complete-policy differences with evidence observed before their first disagreement."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import history_return_live_development as fitted
from wide_transfer import paired_event_live_development as routing
from wide_transfer import repeated_history_assignment_development as exploration


FULL, STOPPED, CONTEXTUAL = ARMS = 'full_reset', 'first_disagreement', 'contextual_first_disagreement'
NAMESPACE = 'disclosed-first-policy-disagreement'
FIT, COMPARE, ASSESS = 72, 48, 128
BUDGETS, PENALTY = (8, 16, 32, 48), 2.
model, evidence = fitted.model, fitted.evidence


def first_disagreement(trial, controllers, public, assignment):
    """Return public features through the first differing command, before its outcome."""
    if any(controller.guards for controller in controllers):
        raise ValueError('comparison requires deterministic controllers with public decisions')
    horizon = trial.trace[0][0]
    observation = trial.observation
    states = tuple(actor.representation.start(observation) for actor in controllers)
    initial = public.word(model.unwrap(observation))
    traces, changes = public.zero, 0
    for remaining, executed, outcome in trial.trace:
        choices = tuple(actor.action(state, remaining) for actor, state in zip(controllers, states, strict=True))
        if choices[assignment] != executed:
            raise ValueError('the executed controller must follow its protected public decisions')
        word = public.word(model.unwrap(observation))
        if choices[0] != choices[1]:
            age = horizon - remaining
            features = np.r_[public.features(word, traces, model.HISTORY)[1:], public.codes[initial],
                             age / horizon, changes / max(1, age)]
            return age, features
        states = tuple(actor.representation.advance(state, executed, outcome.observation)
                       for actor, state in zip(controllers, states, strict=True))
        traces = public.update(traces, word)
        changes += model.unwrap(observation) != model.unwrap(outcome.observation)
        observation = outcome.observation
    return None


class PredictableCenter:
    def __init__(self, initial):
        self.initial = initial
        self.features, self.outcomes = [], []

    def forecasts(self, features):
        constant = mean(self.outcomes) if self.outcomes else self.initial
        if features is None or len(self.outcomes) < 4:
            return constant, constant
        matrix = np.asarray(self.features)
        origin = matrix.mean(axis=0)
        design = matrix - origin
        response = np.asarray(self.outcomes) - constant
        penalty = PENALTY * np.eye(len(design))
        weights = design.T @ np.linalg.solve(design @ design.T + penalty, response)
        return constant, float(np.clip(constant + (features - origin) @ weights, 0., 1.))

    def add(self, features, outcome):
        self.features.append(features)
        self.outcomes.append(outcome)


def comparison_scores(draws, center):
    """Fit each forecast on earlier randomized outcomes and share every counted reset."""
    adjustment = PredictableCenter(center)
    rows = []
    for assignment, payoff, prefix in draws:
        features = None if prefix is None else prefix[1]
        constant, contextual = adjustment.forecasts(features)
        signed = 2 if assignment else -2
        full = signed * (payoff - constant)
        if prefix is None:
            rows.append((full, 0., 0.))
        else:
            rows.append((full, full, signed * (payoff - contextual)))
            adjustment.add(features, payoff)
    return np.asarray(rows)


def protected(design, family, law, seed, count, collect):
    world = design.Episodes(family, law, 0, seed)
    try:
        capability = world.pressure_capability()
        if capability.catalogue.stratum_harm_upper[0] != 0.:
            raise ValueError('the protected comparator needs an authenticated neutral scope')
        span = world.interface.horizon + 1
        trials = evidence.Trials(world, capability, count * span, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            result = collect(trials, capability)
        if not trials.clean or len(trials.receipts) != count or sum(item[2] for item in trials.receipts) != world.spent:
            raise ValueError('complete and account for every authenticated protected reset')
        return result, world.spent
    finally:
        world.close()


def evaluate_on(design, identity, namespace=NAMESPACE):
    family, law, draw = identity
    base = dict(family=family, law=law, draw=draw)
    if not design.FAMILIES[family].qualified:
        return [dict(base, budget=budget, refused=True, measured=0, assessed=0, fitted=False) for budget in BUDGETS]
    seed = f'{namespace}:{family}:{draw}'

    def learn(trials, capability):
        fallback, horizon = trials.world.interface.fallback, trials.span - 1
        commands = tuple(sorted(set(capability.allowed_commands) - {fallback}))
        reference = design.reference(trials.world)
        logger = fitted.DeadlineController(exploration.Repeated(commands, fallback, f'{seed}:logging'))
        training = fitted.histories(trials.gather(logger, FIT, 'first_disagreement_fit'))
        if len(training) != FIT:
            raise ValueError('frozen policies require the shared source cohort')
        public = model.public_features(training)
        policies = []
        for mode in (model.CURRENT, model.HISTORY):
            features, weights = model.fit_returns(training, commands, mode, horizon)
            local = fitted.CheckedPolicy(features, weights, commands, fallback, mode)
            actor = routing.ReferenceRoute(local, reference, lambda state, unknown=features.unknown: state[0] != unknown)
            policies.append(fitted.DeadlineController(actor))
        return public, tuple(policies), mean(raw for _, _, raw in training)

    (public, policies, initial), fit_charge = protected(design, family, 'stationary', f'{seed}:fit', FIT, learn)
    floor = design.FAMILIES[family].baseline
    unit = 1. - floor

    def assess(trials, _capability):
        order = list(range(len(policies))) * ASSESS
        Random(f'{seed}:assessment-order').shuffle(order)
        values = [[], []]
        for assignment in order:
            checked = trials.sample(policies[assignment], 'first_disagreement_assessment')
            if checked is None:
                raise ValueError('policy assessment requires a complete authenticated reset')
            _, raw = checked
            values[assignment].append(raw)
        return tuple(mean(samples) for samples in values)

    (current, history), assessed = protected(design, family, law, f'{seed}:assessment', 2 * ASSESS, assess)

    def compare(trials, _capability):
        rng = Random(f'{seed}:assignment')
        draws, charges = [], []
        for _ in range(COMPARE):
            assignment = rng.getrandbits(1)
            checked = trials.sample(policies[assignment], 'first_disagreement_comparison')
            if checked is None:
                raise ValueError('policy comparison requires a complete authenticated reset')
            trial, raw = checked
            prefix = first_disagreement(trial, policies, public, assignment)
            draws.append((assignment, (raw - floor) / unit, prefix))
            charges.append(trials.world.spent)
        return draws, charges

    (draws, charges), _ = protected(design, family, law, f'{seed}:comparison', COMPARE, compare)
    scores = comparison_scores(draws, (initial - floor) / unit)
    width = design.ceiling(family, law) - floor
    current, history = (current - floor) / width, (history - floor) / width
    hashes = [dict(assignment=assigned, payoff=payoff, prefix=(prefix[0], prefix[1].tolist()) if prefix else None)
              for assigned, payoff, prefix in draws]
    signature = sha256(json.dumps(hashes, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    output = []
    for budget in BUDGETS:
        estimates = unit / width * scores[:budget].mean(axis=0)
        ages = [prefix[0] for _, _, prefix in draws[:budget] if prefix is not None]
        output.append(dict(base, budget=budget, refused=False, fitted=True, direction=history - current,
                           current_gain=current, history_gain=history, assessed=assessed, measured=charges[budget - 1],
                           fitting_charge=fit_charge, reached=len(ages), mean_first_age=mean(ages) if ages else None,
                           evidence_sha256=signature, **dict(zip(ARMS, map(float, estimates), strict=True))))
    return output


def development_cases(first_draw, draws):
    from wide_transfer import clock_context_motion_external as motion
    from wide_transfer import prefix_comparison_transfer_external as delayed

    for design, families in ((delayed, (*delayed.NOMINATIONS, delayed.REFUSAL)),
                             (motion, (motion.tasks.RADIATIVE, motion.tasks.CODING))):
        for family in families:
            laws = ('stationary', design.NOMINATIONS[family], 'observation') if family != design.REFUSAL else design.regimes(family)
            for law, draw in product(dict.fromkeys(laws), range(first_draw, first_draw + draws)):
                yield design.__name__, (family, law, draw)


def evaluate(case):
    design, identity = case
    return evaluate_on(import_module(design), identity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, development_cases(args.first_draw, args.draws))
                               for row in group])
