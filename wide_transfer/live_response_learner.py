"""Interleave protected action checks with deployment of a certified policy."""

from dataclasses import dataclass, replace
from functools import partial
from math import log
from random import Random
from statistics import mean

from online_split_audit import log_evidence, lower_mean
from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.observed_repair_development import REPAIR_BATCHES, SCREEN, assignment
from wide_transfer.protected_monitor_development import (CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe, calibrate,
                                                        sample)
from wide_transfer.public_readout_development import expose_public
from wide_transfer.replanning_fit import ReplanningFit, restore as restore_replanning
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.stochastic_decisions import run as previous_run
from wide_transfer.structured_decisions import rollover
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, Translated


ARMS = ("reset_or_return", "reset_or_response")
ATTEMPT_OFFSET = 32768


def previous(environment, seed, budget, schedule=BUDGET):
    factory = partial(ReplanningFit, previous={}, archives={})
    return previous_run(environment, seed, budget, schedule, fit_factory=factory)


class LiveTranslation(Translated):
    def action(self, context, remaining, abort=False):
        old = self.base.action(context, remaining, abort)
        action = self.mapping.get(old, old)
        expected = self.base.guards.get((context, old))
        if expected is None:
            self.guards.pop((context, action), None)
        else:
            self.guards[context, action] = expected
        return action

    def record(self):
        return dict(super().record(), live_guard_transport=True)


def restore(record, horizon):
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        cls = LiveTranslation if record.get("live_guard_transport") else Translated
        return cls(restore(record["transport"], horizon), dict(record["mapping"]))
    return restore_replanning(record, horizon)


@dataclass
class Monitor:
    model: object
    actions: tuple
    cap: int
    rng: Random
    lanes: dict

    @classmethod
    def fit(cls, world, seed, arm):
        model, baseline, actions, cap = calibrate(world, seed)
        lanes = {column: SequentialRanks(f"pulse-ranks:{seed}:{column}", [row[column] for row in baseline])
                 for column in (0, 3 if arm == ARMS[0] else 2)}
        return cls(model, actions, cap, Random(f"pulse-deployment:{seed}"), lanes)

    def alarm(self, world):
        scores = self.model.score(sample(world, self.actions, self.rng, world.spent + self.cap))
        values = [rank.observe(scores[column]) for column, rank in self.lanes.items()]
        return max(values) >= 40

    def translate(self, world, policy, seed, limit):
        if world.spent + REPAIR_BATCHES * self.cap > limit:
            return None
        rng = Random(f"pulse-repair:{seed}")
        batches = [sample(world, self.actions, rng, world.spent + self.cap) for _ in range(REPAIR_BATCHES)]
        mapping = assignment(self.model, self.actions, batches[::2])
        if mapping is None or mapping != assignment(self.model, self.actions, batches[1::2]):
            return None
        return DeadlineController(LiveTranslation(policy.base, mapping))


def save(learned, policy):
    record = policy.record()
    key = identifier(record)
    learned["records"].setdefault(key, record)
    return key


def deploy(world, candidate, proof, key, learned, budget, monitor, attempt):
    horizon = world.interface.horizon
    cap = horizon + 1
    floor = world.interface.fixed_retreat
    while world.spent + cap <= budget:
        start, trials, event = world.spent, [], None
        expiry = min(budget, start + BUDGET.lease)
        payout_floor = max(floor, mean(proof["returns"]) - 0.15)
        missing_ceiling = 1 - lower_mean([1 - value for value in proof["missing"]], 0.01)
        try:
            while world.spent + cap <= budget and (world.spent < expiry or not trials):
                if monitor is not None and world.spent + cap + monitor.cap <= budget and monitor.alarm(world):
                    event = dict(time=world.spent, reward_only=False, stage="pulse")
                    break
                trial = episode(world, budget, candidate)
                trials.append(trial)
                if trial.alarm is not None:
                    event = dict(time=trial.alarm[0], reward_only=trial.alarm[1], stage="guard")
                    break
                losses = [1 - t.returned for t in trials]
                missing = [float(candidate.representation.start(t.observation) not in candidate.table) for t in trials]
                if log_evidence(losses, 1 - payout_floor) > -log(0.01) or log_evidence(missing, missing_ceiling) > -log(0.01):
                    event = dict(time=world.spent, reward_only=False, stage="distribution")
                    break
        finally:
            if trials:
                learned["tickets"].append(dict(policy=key, start=start, end=world.spent, returns=[t.returned for t in trials]))
        if event is not None:
            learned["alarms"].append(event)
            return attempt, event
        if world.spent + cap > budget:
            if trials:
                learned["tickets"][-1]["end"] = budget
            break
        attempt += 1
        proof = rollover(trials, candidate, world.interface, attempt)
        if proof is None:
            event = dict(time=world.spent, reward_only=False, stage="return")
            learned["alarms"].append(event)
            return attempt, event
        learned["cycles"].append(dict(renewal=True, start=start, finish=world.spent, policy=key, proof=proof))
    return attempt, None


def repair(world, incumbent, monitor, seed, learned, budget, attempt, reference, reward_only):
    start = world.spent
    limit = min(budget, start + BUDGET.repair_total)
    proposals = {"incumbent": incumbent}
    translation_limit = limit - world.interface.horizon - 9 - SCREEN
    if not reward_only and (proposal := monitor.translate(world, incumbent, seed, translation_limit)) is not None:
        proposals["transport"] = proposal
    choice, scores = "incumbent", {}
    if len(proposals) > 1:
        choice, scores = select(world, proposals, min(limit, world.spent + SCREEN))
    candidate = proposals[choice]
    boundary = min(limit, world.spent + BUDGET.renew)
    proof = normalized_audit(world.environment, candidate, reference, boundary, attempt + 1, 0.0)
    if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
        raise EnvelopeBreach
    key = save(learned, candidate)
    learned["cycles"].append(dict(start=start, finish=world.spent, bank={name: save(learned, p) for name, p in proposals.items()},
                                  policy=key, selected=choice, proof=proof, screen=scores, goals=0, states=0, retained=0,
                                  forecast=None, fit_interactions=0))
    if proof["bound"] > 0:
        deploy(world, candidate, proof, key, learned, budget, None, attempt + 1)


def run(environment, seed, budget, arm):
    if arm not in ARMS:
        raise ValueError("unknown monitor arm")
    interface = environment.interface
    actions = actions_to_probe(interface)
    reserve = 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    training_end = BUDGET.initial - reserve
    fitting_minimum = BUDGET.fit + max(384, 6 * (interface.horizon + 1) + 2 * BUDGET.reference_trials)
    if (not interface.can_preserve_retreat or interface.horizon < 2 or not actions or training_end < fitting_minimum
        or budget <= BUDGET.initial or budget >= ATTEMPT_OFFSET):
        return dict(previous(environment, seed, budget), probe_calibration=0)

    learned = previous(environment, seed, training_end, replace(BUDGET, initial=training_end))
    key = learned["initial"]
    learned["probe_calibration"] = 0
    breach = any(event["stage"] == "envelope" for event in learned["alarms"])
    reference = Controller(Representation(), interface.fallback)
    try:
        if key is not None and not breach:
            if interface.features and hasattr(getattr(environment, "task", None), "encoder"):
                expose_public(environment)
            world = CheckedTrials(environment)
            monitor = Monitor.fit(world, seed, arm)
            learned["probe_calibration"] = world.spent - training_end
            while world.spent < BUDGET.initial:
                episode(world, BUDGET.initial, reference)
            proof = next(cycle["proof"] for cycle in reversed(learned["cycles"])
                         if cycle["policy"] == key and cycle["proof"]["bound"] > 0)
            candidate = restore(learned["records"][key], interface.horizon)
            attempt, event = deploy(world, candidate, proof, key, learned, budget, monitor, ATTEMPT_OFFSET)
            if event is not None:
                repair(world, candidate, monitor, seed, learned, budget, attempt, reference, event["reward_only"])
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=environment.spent, reward_only=False, stage="envelope"))
    while environment.spent < budget:
        episode(environment, budget, reference)
    return dict(learned, spent=environment.spent, blocked=environment.blocked)
