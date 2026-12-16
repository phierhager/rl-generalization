"""Use the checked command-value proposal in the monitored online learner."""

from dataclasses import replace
from functools import partial

from online_study.learning import Controller, Representation
from wide_transfer.certified_available_feedback import AvailableMemoryFit
from wide_transfer.checked_command_value import CheckedCommandFit, restore
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.live_partial_repair_development import repair_with_context
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, Monitor, deploy, run as previous
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.stochastic_decisions import run as fit_and_audit
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


def run(environment, seed, enforced_floor, use_scoring=True, monitor_arm=ARMS[1]):
    interface = environment.interface
    reference = Controller(Representation(), interface.fallback)
    if not permits_exploration(interface, enforced_floor):
        while environment.spent < TOTAL:
            episode(environment, TOTAL, reference)
        return dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0,
                    spent=environment.spent, blocked=environment.blocked)

    actions = actions_to_probe(interface)
    train_end = BUDGET.initial - 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    minimum = BUDGET.fit + max(384, 6 * (interface.horizon + 1) + 2 * BUDGET.reference_trials)
    if interface.horizon < 2 or not actions or train_end < minimum:
        return previous(environment, seed, TOTAL, monitor_arm)

    if interface.features:
        expose_public(environment)
    fit_type = CheckedCommandFit if use_scoring else AvailableMemoryFit
    factory = partial(fit_type, previous={}, archives={})
    learned = fit_and_audit(environment, seed, train_end, replace(BUDGET, initial=train_end), fit_factory=factory)
    learned["probe_calibration"] = 0
    key = learned["initial"]
    breach = any(event["stage"] == "envelope" for event in learned["alarms"])
    try:
        if key is not None and not breach:
            world = CheckedTrials(environment)
            monitor = Monitor.fit(world, seed, monitor_arm)
            learned["probe_calibration"] = world.spent - train_end
            while world.spent < BUDGET.initial:
                episode(world, BUDGET.initial, reference)
            proof = next(cycle["proof"] for cycle in reversed(learned["cycles"])
                         if cycle["policy"] == key and cycle["proof"]["bound"] > 0)
            policy = restore(learned["records"][key], interface.horizon)
            attempt, event = deploy(world, policy, proof, key, learned, TOTAL, monitor, ATTEMPT_OFFSET)
            if event is not None:
                repair_with_context(world, policy, monitor, seed, learned, TOTAL, attempt, reference,
                                    event["reward_only"], "identified_decisions")
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=environment.spent, reward_only=False, stage="envelope"))
    while environment.spent < TOTAL:
        episode(environment, TOTAL, reference)
    return dict(learned, spent=environment.spent, blocked=environment.blocked)
