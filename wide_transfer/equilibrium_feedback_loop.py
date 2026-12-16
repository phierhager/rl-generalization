"""Use protected feedback proposals in the monitored learner and fresh repair."""

from dataclasses import replace
from functools import partial
from random import Random

import numpy as np

from online_study.learning import Controller, Representation
from wide_transfer.checked_command_loop import run as run_checked_commands
from wide_transfer.checked_command_value import CheckedCommandFit, restore as restore_checked
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_feedback_development import EFFORT_WEIGHTS, PROBE_LENGTH, EquilibriumPolicy, LearnedDynamics
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.live_partial_repair_development import RecordedTranslation
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, LiveTranslation, Monitor, deploy, save
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.stochastic_decisions import run as fit_and_audit
from wide_transfer.structured_decisions import build_bank, learn_trial, screen
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, Translated


class RecordedEquilibrium(EquilibriumPolicy):
    fields = ("actions", "active", "center", "scale", "transition", "offsets", "equilibrium")

    def contradiction(self, context, action, result):
        return False

    def record(self):
        data = {field: getattr(self.model, field).tolist() for field in self.fields}
        return dict(equilibrium_feedback=dict(data, costs=np.asarray(self.costs).tolist(), effort=self.effort.tolist()),
                    rows=[], fallback=self.fallback)

    @classmethod
    def from_record(cls, record):
        data = record["equilibrium_feedback"]
        model = LearnedDynamics.__new__(LearnedDynamics)
        for field in cls.fields:
            setattr(model, field, np.asarray(data[field]))
        policy = cls.__new__(cls)
        policy.model, policy.fallback = model, record["fallback"]
        policy.guards, policy.table = {}, {}
        policy.costs, policy.effort = np.asarray(data["costs"]), np.asarray(data["effort"])
        return policy


def uses_equilibrium(record):
    while record:
        if "equilibrium_feedback" in record:
            return True
        record = record.get("deadline") or record.get("transport")
    return False


def restore(record, horizon):
    if not uses_equilibrium(record):
        return restore_checked(record, horizon)
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        if record.get("identified_transport"):
            translation = RecordedTranslation
        else:
            translation = LiveTranslation if record.get("live_guard_transport") else Translated
        return translation(restore(record["transport"], horizon), dict(record["mapping"]))
    return RecordedEquilibrium.from_record(record)


class FeedbackFit(CheckedCommandFit):
    def __init__(self, interface, seed, baseline, enable_feedback):
        super().__init__(interface, seed, baseline, previous={}, archives={})
        self.feedback_enabled = enable_feedback
        self.randomized = Random(f"equilibrium-pulses:{seed}")
        self.probes = None
        self.model = None
        self.feedback_options = {}

    def advance(self, world, limit, effort):
        start = world.spent
        horizon, fallback = world.interface.horizon, world.interface.fallback
        actions = tuple(sorted((set(world.interface.deployment) & set(world.interface.protected)) - {fallback}))
        length = min(PROBE_LENGTH, horizon - 1)
        half = (limit - start) // 2
        if self.probes is None and self.state.interface.features and actions and half >= 9 * (length + 2):
            super().advance(world, start + half, min(effort, half))
            self.probes = []
            while world.spent + length + 2 <= limit:
                pulse = ContextPulse(tuple(self.randomized.choices(actions, k=length)), horizon, fallback)
                trial = episode(world, limit, pulse)
                self.probes.append(trial)
                learn_trial(self, trial, fallback)
            self.model = LearnedDynamics(self.probes, actions)
            if self.model.checked and self.feedback_enabled:
                self.feedback_options = {
                    f"equilibrium_{index}": RecordedEquilibrium(self.model, horizon, fallback, weight, horizon)
                    for index, weight in enumerate(EFFORT_WEIGHTS)
                }
        if world.spent < limit:
            super().advance(world, limit, max(0, effort - (world.spent - start)))

    def bank(self):
        bank = super().bank()
        if self.model is not None and self.model.checked:
            bank.update({f"equilibrium_{i}": bank["compact"] for i in range(len(EFFORT_WEIGHTS))})
            bank.update(self.feedback_options)
        return bank


def fresh_repair(world, incumbent, learned, factory, reference, seed, attempt):
    start = world.spent
    interface = world.interface
    limit = min(TOTAL, start + BUDGET.repair_total)
    horizon, floor = interface.horizon, interface.fixed_retreat
    if limit - start < BUDGET.repair_fit + 6 * (horizon + 1) + 16:
        return None
    fit = factory(interface, f"equilibrium-repair:{seed}", floor)
    fit.advance(world, start + BUDGET.repair_fit, BUDGET.repair_fit)
    bank = dict(build_bank(fit), incumbent=incumbent)
    chosen, scores = screen(world, bank, limit - horizon - 9, BUDGET)
    candidate = bank[chosen]
    proof = normalized_audit(world.environment, candidate, reference, min(limit, world.spent + BUDGET.renew), attempt, 0.0)
    if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
        raise EnvelopeBreach
    key = save(learned, candidate)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=chosen, proof=proof,
                                  bank={name: save(learned, option) for name, option in bank.items()}, screen=scores,
                                  fit_interactions=BUDGET.repair_fit, fresh_feedback=True,
                                  goals=sum(trial.returned > floor for trial in fit.trials),
                                  model_checked=fit.model is not None and fit.model.checked))
    return (candidate, proof, key) if proof["bound"] > 0 else None


def run(environment, seed, enforced_floor, enable_feedback):
    interface = environment.interface
    monitor_arm = ARMS[1]
    actions = actions_to_probe(interface)
    calibration = 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    training_end = BUDGET.initial - calibration
    required = BUDGET.fit + max(384, 6 * (interface.horizon + 1) + 2 * BUDGET.reference_trials)
    if (not permits_exploration(interface, enforced_floor) or not interface.features
            or interface.horizon < 2 or not actions or training_end < required):
        return run_checked_commands(environment, seed, enforced_floor)

    expose_public(environment)
    factory = partial(FeedbackFit, enable_feedback=enable_feedback)
    learned = fit_and_audit(environment, seed, training_end, replace(BUDGET, initial=training_end), fit_factory=factory)
    learned["probe_calibration"] = 0
    key = learned["initial"]
    reference = Controller(Representation(), interface.fallback)
    try:
        if key is not None and not any(event["stage"] == "envelope" for event in learned["alarms"]):
            world = CheckedTrials(environment)
            monitor = Monitor.fit(world, seed, monitor_arm)
            learned["probe_calibration"] = world.spent - training_end
            while world.spent < BUDGET.initial:
                episode(world, BUDGET.initial, reference)
            proof = next(cycle["proof"] for cycle in reversed(learned["cycles"])
                         if cycle["policy"] == key and cycle["proof"]["bound"] > 0)
            policy = restore(learned["records"][key], interface.horizon)
            attempt, event = deploy(world, policy, proof, key, learned, TOTAL, monitor, ATTEMPT_OFFSET)
            if event is not None:
                repair = fresh_repair(world, policy, learned, factory, reference, seed, attempt + 1)
                if repair is not None:
                    monitor = (Monitor.fit(world, f"equilibrium-repair:{seed}", monitor_arm)
                               if world.spent + calibration + BUDGET.lease <= TOTAL else None)
                    deploy(world, *repair, learned, TOTAL, monitor, attempt + 1)
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=environment.spent, reward_only=False, stage="envelope"))
    while environment.spent < TOTAL:
        episode(environment, TOTAL, reference)
    return dict(learned, spent=environment.spent, blocked=environment.blocked)
