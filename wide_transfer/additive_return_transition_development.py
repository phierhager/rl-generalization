"""Measure what an additive terminal fit and a public transition forecast contribute."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.first_disagreement_comparison import protected
from wide_transfer import protected_numeric_challenger_development as previous


NAMESPACE = 'engineering-additive-return-transition'
ARMS = 'conditional_score', 'additive_reward', 'additive_one_step', 'additive_two_step'
DRAWS = range(2308120, 2308136)
FIT, VALIDATE, ASSESS = (24, 48), 16, 24
CASES = tuple(product((previous.FROST, previous.DELTA), ('dynamics', 'objective', 'observation')))
CREDIT = previous.credit
PENALTY = CREDIT.ordinary.credit.returns.PENALTY
TRANSITION_RIDGE = .08


class Features:
    def __init__(self, geometry, commands, horizon):
        self.geometry, self.commands, self.horizon = geometry, commands, horizon
        self.index = {command: index for index, command in enumerate(commands)}
        self.one_hot = np.eye(len(commands))
        self.contrast = self.one_hot - 1. / len(commands)
        self.cache = {}

    def feature(self, word):
        if word not in self.cache:
            self.cache[word] = self.geometry.features(word)
        return self.cache[word]

    def summaries(self, histories):
        state, action, values = [], [], []
        for readings, commands, payout in histories:
            samples = [(feature, self.contrast[self.index[command]])
                       for word, command in zip(readings[:len(commands)], commands, strict=True)
                       if command in self.index and (feature := self.feature(word)) is not None]
            if not samples:
                return None
            context, assigned = map(np.asarray, zip(*samples, strict=True))
            state.append(context.sum(axis=0) / self.horizon)
            action.append((context.T @ assigned / self.horizon).ravel())
            values.append(payout)
        return np.asarray(state), np.asarray(action), np.asarray(values)

    def transitions(self, histories):
        context, successor = ([[] for _ in self.commands] for _ in range(2))
        for readings, commands, _ in histories:
            observed = map(self.feature, readings)
            before = next(observed)
            for after, command in zip(observed, commands, strict=True):
                if before is not None and after is not None and command in self.index:
                    index = self.index[command]
                    context[index].append(before)
                    successor[index].append(after)
                before = after
        return tuple(map(np.asarray, context)), tuple(map(np.asarray, successor))


def fit_dual(design, returns):
    center = design.mean(axis=0)
    means = returns.mean()
    centered = design - center
    weights = centered.T @ np.linalg.solve(centered @ centered.T + PENALTY * np.eye(len(centered)), returns - means)
    return weights, float(means - center @ weights)


def transition_fit(data):
    source, after = data
    if any(len(rows) < 2 for rows in source):
        return None
    weights = []
    for x, y in zip(source, after, strict=True):
        h = x.T @ x + TRANSITION_RIDGE * np.eye(x.shape[1])
        weights.append(np.linalg.solve(h, x.T @ y))
    observed = np.concatenate((*source, *after))
    return np.asarray(weights), observed.min(axis=0), observed.max(axis=0)


class Lookahead(previous.live.Policy):
    def __init__(self, geometry, command_value, fallback, commands, transition, depth):
        super().__init__(geometry, command_value, commands, fallback)
        self.transition, self.lower, self.upper = transition
        self.depth = depth

    def values(self, features, depth):
        immediate = features @ self.weights
        if depth == 0:
            return immediate
        next_features = np.clip(np.einsum('...i,aij->...aj', features, self.transition), self.lower, self.upper)
        return immediate + self.values(next_features, depth - 1).max(axis=-1)

    def action(self, state, remaining, abort=False):
        features = None if abort else self.geometry.features(state)
        if features is None:
            return self.fallback
        index = int(np.argmax(self.values(features, min(self.depth, max(0, remaining-2)))))
        return self.commands[index]


def forecast_error(features, transition, test, directions):
    matrix, lower, upper = transition
    previous_state, next_state = features.transitions(test)
    errors = [next_state[arm] - np.clip(rows @ matrix[arm], lower, upper)
              for arm, rows in enumerate(previous_state) if len(rows)]
    if not errors:
        return None, None
    residual = np.concatenate(errors)
    decision_error = residual @ directions
    decision_error -= decision_error.mean(axis=1, keepdims=True)
    return float(np.mean(residual**2)), float(np.mean(decision_error**2))


def exact_support(source, assessment, commands):
    unique = {(word, command) for words, pressed, _ in source
              for word, command in zip(words[:len(pressed)], pressed, strict=True) if command in commands}
    locations = [(word, command) for words, pressed, _ in assessment
                 for word, command in zip(words[:len(pressed)], pressed, strict=True) if command in commands]
    return sum(observed not in unique for observed in locations), len(locations)


def relative_design_radius(design, delta):
    """Project the candidate shift onto directions weakly identified by the fit."""
    centered = design - design.mean(axis=0)
    cross = centered @ delta
    dual = centered @ centered.T + PENALTY * np.eye(len(centered))
    return float(np.sqrt(max(0., (delta @ delta - cross @ np.linalg.solve(dual, cross)) / PENALTY)))


def evaluate(case):
    (family, law), draw = case
    panel = previous.disclosed
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'
    scout = CREDIT.ordinary.credit.protected_scout
    (training, commands, fallback, horizon, _, fit_charges), _ = scout(panel, (family, law, draw), f'{seed}:fitting',
                                                                       count=FIT[-1], with_witness=False)
    (test, _, _, _, _, _), _ = scout(panel, (family, law, draw), f'{seed}:validation', count=VALIDATE, with_witness=False)
    floor = panel.FAMILIES[family].baseline
    width = panel.ceiling(family, law) - floor
    rows = []
    for count in FIT:
        common = dict(family=family, law=law, draw=draw, fit=count, fit_charge=sum(fit_charges[:count]))
        source = training[:count]
        geometry = previous.live.select_layout(source, commands, fallback)
        if geometry is None:
            rows.extend(dict(common, arm=arm, identified=False) for arm in ARMS)
            continue
        features = Features(geometry, commands, horizon)
        fitting, validating = features.summaries(source), features.summaries(test)
        transition = transition_fit(features.transitions(source))
        if fitting is None or validating is None or transition is None:
            rows.extend(dict(common, arm=arm, identified=False) for arm in ARMS)
            continue
        state, actions, labels = fitting
        test_state, test_action, test_value = validating
        design, validation = np.column_stack((state, actions)), np.column_stack((test_state, test_action))
        reward, intercept = fit_dual(design, labels)
        state_weights, action_weights = reward[:state.shape[1]], reward[state.shape[1]:].reshape(-1, len(commands))
        action_only, offset = fit_dual(actions, labels)
        joint_error = float(np.mean((test_value - intercept - validation @ reward)**2))
        action_error = float(np.mean((test_value - offset - test_action @ action_only)**2))
        conditional, _ = CREDIT.fit(source, geometry, commands, horizon)
        public_error, decision_error = forecast_error(features, transition, test, action_weights)
        local_score = state_weights[:, None] + action_weights
        policies = (previous.live.Policy(geometry, conditional[1], commands, fallback),
                    previous.live.Policy(geometry, action_weights, commands, fallback),
                    *(Lookahead(geometry, local_score, fallback, commands, transition, depth) for depth in (1, 2)))
        for arm, policy in zip(ARMS, policies, strict=True):
            controller = previous.live.live.DeadlineController(policy)

            def inspect(trials, _cap):
                return previous.live.live.histories(
                    trials.gather(controller, ASSESS, 'additive_reward_transition_assessment'))

            histories, _ = protected(panel, family, law, f'{seed}:assessment', ASSESS, inspect)
            assessed = [payout for _, _, payout in histories]
            unseen, requests = exact_support(source, histories, commands)
            candidate = features.summaries(histories)
            optimism = radius = None
            if candidate is not None:
                state_path, action_path, _ = candidate
                visits = np.column_stack((state_path, action_path))
                optimism = float(mean(intercept + visits @ reward) - mean(assessed)) / width
                radius = relative_design_radius(design, visits.mean(axis=0) - design.mean(axis=0))
            rows.append(dict(common, arm=arm, identified=True, joint_error=joint_error, action_only_error=action_error,
                             public_transition_error=public_error, decision_transition_error=decision_error,
                             gain=(mean(assessed)-floor) / width, raw_loss=min(assessed) < floor,
                             unseen_requests=unseen, requests=requests, on_trajectory_optimism=optimism,
                             relative_design_radius=radius))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = product(CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
