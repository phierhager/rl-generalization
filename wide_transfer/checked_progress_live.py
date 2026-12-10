"""Offer a revalidated goal during the existing monitored repair cycle."""

from online_study.learning import Controller, Representation
from wide_transfer import adaptive_structure_learner as structure
from wide_transfer import public_response_learner as response
from wide_transfer import temporal_portfolio_learner as temporal
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import compare
from wide_transfer.delayed_progress import fit_goal, trajectories
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.guarded_completion import GuardedCompletion
from wide_transfer.guarded_counter import GuardedCounter
from wide_transfer.guarded_writes import GuardedWrites
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, deploy, save
from wide_transfer.progress_reuse_development import FIT, capture_prefix, repair_candidates
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.recorded_progress import RecordedProgress
from wide_transfer.response_live_development import ObservedTrials
from wide_transfer.response_transport_live_development import repair
from wide_transfer.transport_learner import EnvelopeBreach, empty_proof
from wide_transfer.transport_response_learner import Monitors, ResponseWatch, run as predecessor


ABSOLUTE_AUDIT = 1024
RELATIVE_AUDIT = 1024


def reuse(world, prefix, incumbent, reference, learned, seed, end, attempt):
    start = world.spent
    if start < BUDGET.initial or end - start < FIT + ABSOLUTE_AUDIT + RELATIVE_AUDIT:
        return None, attempt
    interface = world.interface
    actions = tuple(action for action in interface.deployment if action in interface.protected and action != interface.fallback)
    initial = list(trajectories(prefix, actions, interface.fixed_retreat))
    prior, _ = fit_goal(initial[::2], initial[1::2])
    if prior is None:
        return None, attempt

    choices, checked = repair_candidates(world.environment, seed, prefix)
    stage = dict(start=start, finish=world.spent, checked=checked["prior_goal_checked"], offered=checked["prior_proposal"],
                 absolute_gain=None, relative=False, released=False)
    learned["progress_repairs"].append(stage)
    if not checked["prior_proposal"]:
        return None, attempt
    policy = RecordedProgress.from_policy(choices["checked_prior_goal"])
    attempt += 1
    proof = normalized_audit(world.environment, policy, reference, world.spent + ABSOLUTE_AUDIT, attempt, 0.)
    if proof["reason"] == "unverified_envelope" and proof["alarm"]:
        raise EnvelopeBreach
    stage.update(absolute_gain=proof["bound"], finish=world.spent)
    if proof["bound"] <= 0:
        return None, attempt

    attempt += 1
    # This route can run once. Its relative comparison has its own error allowance.
    evidence = compare(world, incumbent, policy, min(end, world.spent + RELATIVE_AUDIT), f"progress-switch:{seed}",
                       attempt=1, stop_on_disagreement=True)
    if evidence.paid_losses:
        raise EnvelopeBreach
    stage.update(relative=evidence.disagreement_time is not None, finish=world.spent)
    if not stage["relative"]:
        return None, attempt
    # Calibrate the release on the policy's own independent audit episodes.
    key = save(learned, policy)
    stage.update(released=True, policy=key)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected="checked_progress", proof=proof,
                                  bank={"checked_progress": key}, screen={}, retained=0, goals=0, states=0,
                                  forecast=None, fit_interactions=FIT))
    return (policy, proof, key), attempt


def run(environment, seed, floor, arm=ARMS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    training_end = BUDGET.initial - 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    minimum = max(768, 8 * (interface.horizon + 1))
    if (not permits_exploration(interface, floor) or not 0 < interface.features <= 256 or interface.horizon < 12
            or not 2 <= len(actions) <= 20 or training_end < BUDGET.fit + minimum):
        return predecessor(environment, seed, floor, arm)

    prefix = []
    capture_prefix(environment, prefix)
    world = ObservedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0,
                   layout_repair=[], completion_repair=[], response_monitors=[], progress_repairs=[])
    first, calibration = {}, None
    initial_monitor = True
    progress_attempted = False
    try:
        release, _ = response.fit_offer(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0,
                                        response_end=BUDGET.initial)
        monitor_seed, attempt = seed, ATTEMPT_OFFSET
        if release is not None:
            learned["initial"] = release[2]
        while release is not None:
            incumbent = release[0]
            pulses = None if isinstance(incumbent.base, RecordedProgress) else structure.monitor_for(
                world, incumbent, monitor_seed, arm, first if initial_monitor else None)
            if initial_monitor and isinstance(pulses, temporal.InitialMonitor):
                calibration = pulses
            initial_monitor = False
            watch = ResponseWatch(incumbent.base, monitor_seed) if isinstance(incumbent.base, RecordedResponse) else None
            started = world.spent
            world.watch = watch
            try:
                monitor = Monitors(pulses, watch) if watch is not None else pulses
                attempt, alarm = deploy(world, *release, learned, TOTAL, monitor, attempt)
            finally:
                world.watch = None
            if watch is not None:
                learned["response_monitors"].append(dict(start=started, finish=world.spent, policy=release[2],
                                                         calibration=len(watch.ranks.scores), ready=watch.ready, signal=watch.time))
            end = min(TOTAL, world.spent + BUDGET.repair_total)
            if alarm is None or end - world.spent < BUDGET.repair_fit + minimum:
                break
            monitor_seed = f"repair:{seed}:{attempt}"
            release, attempt = structure.recheck(world, incumbent, learned, reference, monitor_seed, end, attempt)
            if release is None and not progress_attempted and world.spent >= BUDGET.initial:
                progress_attempted = True
                release, attempt = reuse(world, prefix, incumbent, reference, learned, monitor_seed, end, attempt)
            if release is None and end - world.spent >= BUDGET.repair_fit + minimum:
                if isinstance(incumbent.base, (GuardedCompletion, GuardedCounter, GuardedWrites, RecordedProgress)):
                    incumbent = None
                if incumbent is not None:
                    release, attempt = repair(world, learned, reference, monitor_seed, end, BUDGET.repair_fit, attempt, incumbent)
                else:
                    release, attempt = response.fit_offer(world, learned, reference, monitor_seed, end, BUDGET.repair_fit, attempt)
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
        if not learned["cycles"]:
            key = save(learned, reference)
            learned["cycles"].append(dict(start=0, finish=world.spent, policy=key, selected="retreat", bank={"retreat": key},
                                          screen={}, proof=empty_proof("unverified_envelope"), goals=0, states=0,
                                          retained=0, forecast=None, fit_interactions=world.spent))
    retreat_start = world.spent
    while world.spent < TOTAL:
        episode(world, TOTAL, reference)
    if calibration is not None:
        learned["probe_calibration"] = calibration.calibration_cost
    return dict(learned, spent=world.spent, blocked=environment.blocked, initial_monitor_ready=first.get("ready"),
                retreat_start=retreat_start)
