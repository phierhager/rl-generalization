"""Budgeted interaction and freezing, independent of oracle evaluation."""

import hashlib
import json
from dataclasses import dataclass
from math import exp
from random import Random

from .learning import Controller, LearningState, PairedAudit, PlanningModel, Representation, signature
from .worlds import DEVELOPMENT, ProtectedEpisodes, make_world


METHODS = ("directed", "uniform", "disagreement", "cold")
FULL_BUDGETS = (256, 512, 1024, 1536, 2048, 2304, 2560, 3072, 4096)
SMOKE_BUDGETS = (64, 128, 192, 256)
FULL_SHIFT, SMOKE_SHIFT = 2048, 128
DEV_SEEDS = range(16)
FULL_SEEDS = range(21_000, 21_256)
SMOKE_SEEDS = range(30_000, 30_001)
UNINFORMATIVE = (0.25,) * 4
MIN_PROPOSED_GAIN = 0.02
PROBE_REFRESH = 96


def identifier(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


@dataclass
class Attempt:
    controller: Controller
    key: str
    audit: PairedAudit
    proposed_gain: float


class Interaction:
    def __init__(self, environment, seed, prior, method, trace):
        self.environment = environment
        self.interface = environment.interface
        self.rng = Random(seed)
        self.prior = prior
        self.method = method
        self.trace = trace
        self.learner = LearningState(self.interface, prior)
        self.reference = Controller(Representation(), self.interface.fallback)
        self.active_actions = [token for token in self.interface.protected if token != self.interface.fallback]
        self.active = None
        self.active_key = None
        self.estimated_return = None
        self.monitor = None
        self.attempt = None
        self.attempts = 0
        self.plan_epoch = -PROBE_REFRESH
        self.probe_policy = None
        self.policies = {}
        self.events = []

    def freeze(self, controller):
        record = controller.record()
        key = identifier(record)
        self.policies.setdefault(key, record)
        return key

    def invalidate(self, budget, row):
        self.events.append(dict(kind="invalidate", budget=budget, policy=self.active_key, row=row))
        self.active = self.active_key = self.estimated_return = None
        self.attempt = self.monitor = self.probe_policy = None
        self.learner = LearningState(self.interface, self.prior)

    def episode(self, limit, role, controller=None, audit_key=None):
        start_budget = self.environment.spent
        if start_budget >= limit:
            raise ValueError("episode has no reset budget")
        start = self.environment.reset()
        steps, observations = [], []
        monitor = self.active or self.monitor
        context = controller.representation.start(start) if controller else ()
        check_context = monitor.representation.start(start) if monitor else ()
        aborted = False
        for remaining in range(self.interface.horizon, 0, -1):
            if self.environment.spent == limit:
                break
            action = controller.action(context, remaining, aborted) if controller else self.rng.choice(self.active_actions)
            if role == "probe" and action == self.interface.fallback and not aborted:
                action = self.rng.choice(self.active_actions)
            prediction = monitor.guards.get((check_context, action)) if monitor else None
            executed, outcome = self.environment.step(action)
            steps.append((remaining, executed, outcome))
            observations.append((action, executed, outcome, prediction))
            if prediction is not None and prediction != signature(outcome):
                self.invalidate(self.environment.spent, (check_context, executed, prediction, signature(outcome)))
                monitor = None
            if controller:
                aborted = aborted or controller.contradiction(context, executed, outcome)
                context = controller.representation.advance(context, executed, outcome.observation)
            if monitor:
                check_context = monitor.representation.advance(check_context, executed, outcome.observation)
            if outcome.done:
                break
        self.environment.truncate()
        self.learner.learn(start, steps)
        self.trace(dict(role=role, start_budget=start_budget, end_budget=self.environment.spent,
                        observation=start, steps=observations, audit_policy=audit_key,
                        completed=bool(steps and steps[-1][-1].done)))
        return sum(outcome.reward for _, _, outcome in steps)

    def probe(self, limit):
        while self.environment.spent < limit:
            if self.method != "uniform" and (self.probe_policy is None or
                                             self.environment.spent - self.plan_epoch >= PROBE_REFRESH):
                ranked = self.learner.ranked()
                predictor = (next(model for model in ranked if model.representation.kind) if
                             self.method == "disagreement" else ranked[0])
                model = PlanningModel(predictor, self.learner)
                self.probe_policy = model.plan(probe=self.method)
                self.plan_epoch = self.environment.spent
            self.episode(limit, "probe", self.probe_policy)

    def propose(self):
        proposals = []
        for predictor in self.learner.ranked()[:2]:
            model = PlanningModel(predictor, self.learner)
            controller = model.plan()
            forecast = model.forecast(controller)
            proposals.append((controller, forecast))
        eligible = [proposal for proposal in proposals if proposal[1]["gain"] > MIN_PROPOSED_GAIN]
        return max(eligible or proposals, key=lambda proposal: (proposal[1]["lower"], proposal[1]["gain"]))

    def consider(self, controller, forecast):
        self.monitor = controller
        if forecast["gain"] <= MIN_PROPOSED_GAIN:
            return
        proposed_return = forecast["gain"] + self.learner.reference
        if self.estimated_return is not None and proposed_return <= self.estimated_return + 0.03:
            return
        key = self.freeze(controller)
        if key == self.active_key:
            return
        if self.attempt:
            audit = self.attempt.audit
            if key == self.attempt.key:
                return
            # Retain useful independent trials across budget checkpoints.
            if len(audit.differences) < 3 or (sum(audit.differences) > 0 and
                                             forecast["gain"] <= self.attempt.proposed_gain + 0.15):
                return
        self.attempts += 1
        audit = PairedAudit(self.attempts)
        self.attempt = Attempt(controller, key, audit, forecast["gain"])
        self.events.append(dict(kind="attempt", budget=self.environment.spent, policy=key,
                                attempt=self.attempts, alpha=audit.alpha))

    def confirm(self, limit):
        while self.attempt and self.environment.spent + self.interface.horizon + 3 <= limit:
            attempt = self.attempt
            candidate = self.episode(limit, "validation_candidate", attempt.controller, audit_key=attempt.key)
            reference = self.episode(limit, "validation_fallback", self.reference, audit_key=attempt.key)
            if self.attempt is not attempt:
                break
            attempt.audit.add(candidate, reference)
            bound = attempt.audit.positive_bound()
            if bound > 0:
                self.active, self.active_key = attempt.controller, attempt.key
                self.estimated_return = sum(attempt.audit.differences) / len(attempt.audit.differences) + self.learner.reference
                self.events.append(dict(kind="certify", budget=self.environment.spent, policy=attempt.key,
                                        alpha=attempt.audit.alpha, bound=bound, pairs=len(attempt.audit.differences)))
                self.attempt = None
            elif len(attempt.audit.differences) >= 6 and sum(attempt.audit.differences) <= 0:
                self.events.append(dict(kind="abandon", budget=self.environment.spent, policy=attempt.key,
                                        pairs=len(attempt.audit.differences)))
                self.attempt = None


def development_prior(smoke):
    evidence = list(UNINFORMATIVE)
    for family in DEVELOPMENT:
        for seed in list(DEV_SEEDS)[:2] if smoke else DEV_SEEDS:
            world = make_world(family, 16, seed)
            environment = ProtectedEpisodes(world, f"development-environment:{family}:{seed}")
            run = Interaction(environment, f"development-probes:{family}:{seed}", UNINFORMATIVE,
                              "uniform", lambda _: None)
            run.probe(128 if smoke else 512)
            losses = {}
            for model in run.learner.ranked():
                losses.setdefault(model.representation.kind, model.loss)
            best = min(losses.values())
            weights = [exp((best - losses[kind]) / 8) for kind in range(len(evidence))]
            for kind, weight in enumerate(weights):
                evidence[kind] += weight / sum(weights)
    total = sum(evidence)
    # Keep substantial mass on alternative representations when entering a new domain.
    return [0.5 * count / total + 0.5 * uniform for count, uniform in zip(evidence, UNINFORMATIVE, strict=True)]


def interact(family, horizon, seed, scenario, method, prior, smoke, trace):
    world = make_world(family, horizon, seed, scenario)
    # Identical reset and action randomization in each matched comparison arm.
    root = f"online-heldout:{family}:{horizon}:{seed}"
    environment = ProtectedEpisodes(world, f"world:{root}")
    run = Interaction(environment, f"agent:{root}", UNINFORMATIVE if method == "cold" else prior,
                      method, trace)
    checkpoints = SMOKE_BUDGETS if smoke else FULL_BUDGETS
    shift = SMOKE_SHIFT if smoke else FULL_SHIFT
    run.episode(2, "reference", run.reference)
    records = []
    for budget in checkpoints:
        if environment.spent == shift and scenario in ("new_reward", "drift"):
            environment.change_world(world.target(scenario))
        exploration_end = environment.spent + (budget - environment.spent) // 2
        run.probe(exploration_end)
        proposal, forecast = run.propose()
        run.consider(proposal, forecast)
        run.confirm(budget)
        run.probe(budget)
        untested = {action: [0.0, 1.0] for action in
                    sorted(set(environment.interface.deployment) - set(environment.interface.protected))}
        records.append(dict(budget=budget, policy=run.active_key, proposal=run.freeze(proposal),
                            forecast=forecast, unresolved_deployment=untested,
                            violations=environment.violations, blocked=environment.blocked))
    return dict(family=family, horizon=horizon, seed=seed, scenario=scenario, method=method, shift=shift,
                spent=environment.spent, events=run.events, checkpoints=records, policies=run.policies)
