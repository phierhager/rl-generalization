"""Measure the return of a randomized late decision under a common continuation."""

import argparse
from collections import Counter
from csv import DictReader
from dataclasses import replace
from math import comb
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax

from confirmatory.study import write_csv
from wide_transfer.completion_portfolio_learner import CompletionSharedFit
from wide_transfer.core import episode, select
from wide_transfer.delayed_terminal_exploration import probes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.history_return_development import History, Readout
from wide_transfer.panel import REGIMES
from wide_transfer.program_bank_development import checked
from wide_transfer.public_readout_development import RESETS, expose_public
from wide_transfer.response_generalization_panel import NativeEpisodes, WITNESSES, lock
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.virtual_loss_audit_development import possible_loss


ARMS = ("shared_bank", "constant", "independent", "exclusive", "validated")
DRAWS, SHARDS = range(1090300, 1090308), 4
MIN_PER_ACTION, MODEL_MARGIN, GAIN_MARGIN, ERROR = 6, .005, .025, .05
REGULARIZATION, EPSILON = .05, 1e-8
TIMING_BUDGET = 2048
LEVELS = np.asarray((-.75, -.1, .1, .75))


def path(actions, horizon, random):
    return tuple(random.choice(actions) for _ in range(horizon - 1))


def choose_time(family, regime, seed, interface, actions, alternatives, remaining):
    native = expose_public(NativeEpisodes(family, regime, 0, f"timing:{seed}"))
    try:
        world = CheckedTrials(native)
        rng = Random(f"timing-paths:{seed}")
        length = interface.horizon - 1
        ages = (length // 8, length // 4, length // 2, 2 * length // 3)
        cap = max(ages) + 2
        trials = []
        while world.spent + cap <= TIMING_BUDGET:
            commands = path(actions, interface.horizon, rng)[:max(ages)]
            trials.append(episode(world, TIMING_BUDGET, ContextPulse(commands, interface.horizon, interface.fallback)))
        if native.blocked or not trials:
            raise ValueError("the timing scout needs protected complete trials")
        batches = (remaining - world.spent) // (alternatives * (interface.horizon + 1))
        reach = {age: mean(len(trial.trace) > age for trial in trials) for age in (*ages, 0)}
        pivot = max((age for age in ages if reach[age] >= .5 and reach[age] * batches >= 2 * MIN_PER_ACTION), default=0)
        return pivot, trials, world.spent, reach[pivot]
    finally:
        native.close()


def collect(family, regime, seed, interface, actions, probe_actions, pivot, end):
    native = expose_public(NativeEpisodes(family, regime, 0, f"randomization:{seed}"))
    try:
        world = CheckedTrials(native)
        order, exploration = Random(f"order:{seed}"), Random(f"paths:{seed}")
        cap = len(probe_actions) * (interface.horizon + 1)
        trials, data, batch = [], [], 0
        while world.spent + cap <= end:
            for action in order.sample(probe_actions, len(probe_actions)):
                route = list(path(actions, interface.horizon, exploration))
                route[pivot] = action
                trial = episode(world, end, ContextPulse(route, interface.horizon, interface.fallback))
                trials.append(trial)
                if len(trial.trace) > pivot:
                    if trial.trace[pivot][1] != action:
                        raise ValueError("the assigned late command was unavailable")
                    data.append((batch % 2, action, replace(trial, trace=trial.trace[:pivot])))
            batch += 1
        if native.blocked or world.spent > end or not trials:
            raise ValueError("randomized late choices violated the protected study limits")
        return trials, data, world.spent
    finally:
        native.close()


class PrefixFeatures:
    def __init__(self, trials, interface, actions):
        self.readout = Readout(trials)
        self.history = History(self.readout, interface.horizon, actions, "chronological_history", "fixed")

    def __call__(self, initial, trace):
        context = self.history.start(initial)
        observations = [context.current]
        for command, token in trace:
            context = self.history.advance(context, command, token)
            observations.append(context.current)
        observed = np.asarray(observations)
        frequencies = (observed[:, :, None] > LEVELS).mean(axis=0)
        return np.r_[self.history.features(context), frequencies.ravel()]

    def design(self, trials):
        return np.asarray([self(trial.observation, [(command, result.observation) for _, command, result in trial.trace])
                           for trial in trials])


class ResponseModel:
    def __init__(self, current, index, outcome, count, mode):
        self.mode = mode
        self.count = count
        trials = np.bincount(index, minlength=count)
        wins = np.bincount(index, weights=outcome, minlength=count)
        self.probabilities = (wins + .5) / (trials + 1)
        self.discovered = bool(wins.sum())
        self.center = current[:, 1:].mean(axis=0)
        self.scale = np.maximum(current[:, 1:].std(axis=0), .1)
        self.parameters = None
        if mode == "constant" or not self.discovered:
            return

        design = self.normalize(current)
        size = design.shape[1] * count
        coefficients = np.zeros((design.shape[1], count))
        if mode == "exclusive":
            coefficients[0] = np.log(self.probabilities)
            initial = np.r_[coefficients.ravel(), logit(min(self.probabilities.sum(), .98))]
        else:
            coefficients[0] = logit(self.probabilities)
            initial = coefficients.ravel()
        rows = np.arange(len(index))

        def objective(parameters):
            coefficients = parameters[:size].reshape(design.shape[1], count)
            logits = design @ coefficients
            if mode == "exclusive":
                allocation = softmax(logits, axis=1)
                scale = expit(parameters[-1])
                chosen = np.clip(scale * allocation[rows, index], EPSILON, 1 - EPSILON)
                residual = (chosen - outcome) / (1 - chosen)
                derivative = -residual[:, None] * allocation
                derivative[rows, index] += residual
            else:
                chosen = np.clip(expit(logits[rows, index]), EPSILON, 1 - EPSILON)
                derivative = np.zeros_like(logits)
                derivative[rows, index] = chosen - outcome
            penalty = coefficients[1:]
            loss = log_loss(chosen, outcome) + REGULARIZATION / 2 * np.square(penalty).sum()
            gradient = design.T @ derivative / len(index)
            gradient[1:] += REGULARIZATION * penalty
            if mode == "exclusive":
                gradient = np.r_[gradient.ravel(), residual.mean() * (1 - scale)]
            return loss, gradient.ravel()

        result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                          bounds=[(-12., 12.)] * len(initial), options={"maxiter": 200})
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise ValueError("nonfinite late response fit")
        self.parameters = result.x

    def normalize(self, design):
        return np.c_[np.ones(len(design)), np.clip((design[:, 1:] - self.center) / self.scale, -4, 4)]

    def predict(self, design):
        if self.parameters is None:
            return np.broadcast_to(self.probabilities, (len(design), self.count))
        standardized = self.normalize(design)
        coefficients = self.parameters[:standardized.shape[1] * self.count].reshape(standardized.shape[1], self.count)
        logits = standardized @ coefficients
        if self.mode == "exclusive":
            return expit(self.parameters[-1]) * softmax(logits, axis=1)
        return expit(logits)


def log_loss(predicted, outcome):
    clipped = np.clip(predicted, EPSILON, 1 - EPSILON)
    return float(np.mean(-outcome * np.log(clipped) - (1 - outcome) * np.log1p(-clipped)))


def models(data, interface, actions, probe_actions, floor):
    fold = np.asarray([part for part, _, _ in data], dtype=int)
    indices = {action: index for index, action in enumerate(probe_actions)}
    assigned = np.asarray([indices[action] for _, action, _ in data], dtype=int)
    trials = [trial for _, _, trial in data]
    target = np.asarray([(trial.returned - floor) / (1 - floor) for trial in trials])
    if not ((0 <= target) & (target <= 1)).all():
        raise ValueError("a protected late-choice outcome violated the normalized return bounds")
    modes = ARMS[1:4]
    scores = {mode: [] for mode in modes}
    count = len(probe_actions)
    enough = all(np.all(np.bincount(assigned[fold == part], minlength=count) >= MIN_PER_ACTION)
                 for part in (0, 1))
    chosen = "constant"
    if enough:
        for part in (0, 1):
            fit, held = fold == part, fold != part
            encoder = PrefixFeatures([trial for i, trial in enumerate(trials) if fit[i]], interface, actions)
            features = encoder.design(trials)
            for mode in modes:
                model = ResponseModel(features[fit], assigned[fit], target[fit], count, mode)
                forecast = model.predict(features[held])[np.arange(held.sum()), assigned[held]]
                scores[mode].append(log_loss(forecast, target[held]))
        if all(a + MODEL_MARGIN <= b for a, b in zip(scores["independent"], scores["constant"], strict=True)):
            chosen = "independent"
        if all(a + MODEL_MARGIN <= min(b, c) for a, b, c in zip(
                scores["exclusive"], scores["independent"], scores["constant"], strict=True)):
            chosen = "exclusive"
    fitted = dict.fromkeys(modes)
    encoder = PrefixFeatures(trials, interface, actions) if trials else None
    if encoder is not None:
        features = encoder.design(trials)
        for mode in modes:
            fit_mode = mode if enough else "constant"
            fitted[mode] = ResponseModel(features, assigned, target, count, fit_mode)
    return encoder, fitted, scores, enough, chosen


class PivotPolicy:
    def __init__(self, interface, actions, options, pivot, encoder, model, seed):
        self.horizon, self.fallback = interface.horizon, interface.fallback
        self.actions, self.options, self.pivot = actions, options, pivot
        self.encoder, self.model, self.seed = encoder, model, seed
        self.representation = self
        self.guards, self.table = {}, {}

    def start(self, token):
        return path(self.actions, self.horizon, self.seed), token, ()

    def advance(self, context, action, token):
        route, initial, history = context
        return route, initial, (*history, (action, token)) if len(history) < self.pivot else history

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        route, initial, history = context
        step = self.horizon - remaining
        if step != self.pivot:
            return route[step]
        if self.model is None or not self.model.discovered:
            return self.fallback
        features = self.encoder(initial, history)
        return self.options[int(self.model.predict(features[None, :])[0].argmax())]


def assess(family, regime, seed, propose):
    audit = expose_public(NativeEpisodes(family, regime, 0, f"audit:{seed}"))
    try:
        approved = checked(audit, propose("audit"))
    finally:
        audit.close()
    scoring = expose_public(NativeEpisodes(family, regime, 0, f"scoring:{seed}"))
    try:
        world = CheckedTrials(scoring)
        policy, cap = propose("scoring"), world.interface.horizon + 1
        outcomes = [episode(world, world.spent + cap, policy) for _ in range(RESETS)]
        if audit.blocked or scoring.blocked:
            raise ValueError("a late-choice proposal left the protected command catalogue")
        return approved, outcomes
    finally:
        scoring.close()


def case(family, regime, draw):
    seed = f"randomized-pivot:{family}:{draw}"
    interface, actions, diagnostic, deferred, cost = probes(family, regime, seed)
    floor = interface.fixed_retreat
    prefix_actions = tuple(action for action in actions if action not in deferred)
    probe_actions = deferred or actions
    pivot, scout, timing_cost, estimated_reach = choose_time(family, regime, seed, interface, prefix_actions,
                                                           len(probe_actions), BUDGET.initial - cost)
    trials, data, spent = collect(family, regime, seed, interface, prefix_actions, probe_actions, pivot,
                                  BUDGET.initial - cost - timing_cost)
    encoder, fitted, scores, enough, chosen = models(data, interface, actions, probe_actions, floor)
    bank_fit = CompletionSharedFit(interface, f"fit:{seed}")
    for trial in (*diagnostic, *scout, *trials):
        learn_trial(bank_fit, trial, interface.fallback)
    bank = build_bank(bank_fit)
    screening = expose_public(NativeEpisodes(family, regime, 0, f"screening:{seed}"))
    try:
        selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
        if screening.blocked:
            raise ValueError("a screened bank proposal left the protected command catalogue")
        screen_cost = screening.spent
    finally:
        screening.close()

    for arm in ARMS:
        mode = chosen if arm == "validated" else arm

        def propose(stage):
            if arm == "shared_bank":
                return bank[selected]
            return PivotPolicy(interface, prefix_actions, probe_actions, pivot, encoder, fitted[mode],
                               Random(f"{stage}-paths:{seed}"))

        approved, outcomes = assess(family, regime, seed, propose)
        value = mean(trial.returned for trial in outcomes)
        commands = mean(sum(action != interface.fallback for _, action, _ in trial.trace) for trial in outcomes)
        held = scores.get(mode, ())
        yield dict(family=family, regime=regime, draw=draw, arm=arm, mode=mode, supported=enough,
                   probe_actions=len(probe_actions), deferred=len(deferred), fit_interactions=cost + timing_cost + spent,
                   pivot=pivot, estimated_reach=estimated_reach, timing_interactions=timing_cost,
                   randomized=len(data), late_gain=sum(trial.returned > floor for _, _, trial in data),
                   trial_count=len(trials), screen_interactions=screen_cost if arm == "shared_bank" else 0,
                   held_log_loss_a=held[0] if held else None, held_log_loss_b=held[1] if held else None,
                   value=value, approved=approved, released=value if approved else floor, commands=commands,
                   assessment_losses=sum(trial.returned < floor for trial in outcomes),
                   marked=sum(possible_loss(trial, floor, interface.fallback) is not None for trial in outcomes))


def generate(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for regime in REGIMES for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


def summarize(source, output):
    rows = {}
    for file in source.rglob("draws.csv"):
        with file.open(newline="") as table:
            for row in DictReader(table):
                key = row["family"], row["regime"], int(row["draw"]), row["arm"]
                if key in rows:
                    raise ValueError("duplicate late-choice assessment")
                rows[key] = row
    if rows.keys() != {(family, regime, draw, arm) for family in WITNESSES for regime in REGIMES for draw in DRAWS for arm in ARMS}:
        raise ValueError("the late-choice summary requires every registered draw")
    cells, paired = [], []
    fields = ("probe_actions", "deferred", "fit_interactions", "timing_interactions", "pivot", "estimated_reach",
              "randomized", "late_gain", "trial_count", "screen_interactions", "value", "released", "commands",
              "assessment_losses", "marked",
              "held_log_loss_a", "held_log_loss_b")
    for family in WITNESSES:
        for regime in REGIMES:
            for arm in ARMS:
                cohort = [rows[family, regime, draw, arm] for draw in DRAWS]
                modes = Counter(row["mode"] for row in cohort)
                values = {field: [float(row[field]) for row in cohort if row[field]] for field in fields}
                cells.append(dict(family=family, regime=regime, arm=arm, draws=len(cohort),
                                  supported=sum(row["supported"] == "True" for row in cohort),
                                  approved=sum(row["approved"] == "True" for row in cohort),
                                  chose_constant=modes["constant"], chose_independent=modes["independent"],
                                  chose_exclusive=modes["exclusive"],
                                  **{field: mean(column) if column else None for field, column in values.items()}))
        for control in ARMS[:2]:
            deltas = [mean(float(rows[family, regime, draw, "validated"]["released"])
                           - float(rows[family, regime, draw, control]["released"]) for regime in REGIMES) for draw in DRAWS]
            wins, losses = (sum(sign * delta > 1e-12 for delta in deltas) for sign in (1, -1))
            decided = wins + losses
            p = sum(comb(decided, count) for count in range(wins, decided + 1)) / 2 ** decided
            lift = mean(deltas)
            paired.append(dict(family=family, control=control, draws=len(deltas), wins=wins, losses=losses,
                               p=p, lift=lift, passed=lift >= GAIN_MARGIN and p <= ERROR / (2 * len(WITNESSES))))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("generate")
    worker.add_argument("--family", required=True, choices=WITNESSES)
    worker.add_argument("--shard", required=True, type=int, choices=range(SHARDS))
    worker.add_argument("--output", required=True, type=Path)
    report = commands.add_parser("summarize")
    report.add_argument("--source", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    settings = vars(parser.parse_args())
    operation = generate if settings.pop("command") == "generate" else summarize
    operation(**settings)
