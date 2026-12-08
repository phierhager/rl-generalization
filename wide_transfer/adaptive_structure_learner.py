"""Offer independently checked structural controllers through the monitored release loop."""

from itertools import product
from random import Random

from online_study.learning import Controller, Representation
from wide_transfer import completion_portfolio_learner as previous
from wide_transfer import motion_portfolio_learner as motion
from wide_transfer import temporal_portfolio_learner as temporal
from wide_transfer.assignment_repair_development import RecordedAssignment
from wide_transfer.completion_early_repair_development import stop_early
from wide_transfer.completion_live_goal_development import repair_goals
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.copied_effects_development import PairedProbe, fit_effects, observations as write_observations, stage
from wide_transfer.core import episode, select
from wide_transfer.counter_structure_development import fit_counter, fit_hidden_counter, observations as counter_observations
from wide_transfer.decision_switch_audit import compare
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.guarded_completion import GuardedCompletion
from wide_transfer.guarded_counter import GuardedCounter, recheck_counter
from wide_transfer.guarded_writes import GuardedWrites, rebind
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, deploy, save
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.raster_effects import choose_raster
from wide_transfer.raster_effects_development import examples
from wide_transfer.raster_transport import GuardedCoverage
from wide_transfer.recorded_terminal_feedback import RecordedTerminalFeedback, propose_terminal
from wide_transfer.structured_decisions import build_bank, learn_trial, screen
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, empty_proof


RESTORE = {"checked_writes": GuardedWrites, "counter_feedback": GuardedCounter, "terminal_feedback": RecordedTerminalFeedback}


def structure_kind(record):
    payload = (record or {}).get("deadline", {})
    return next((key for key in RESTORE if key in payload), None)


def restore(record, interface):
    kind = structure_kind(record)
    return RESTORE[kind].restore(record["deadline"]) if kind is not None else previous.restore(record, interface)


def fit_probes(world, seed, effort, actions):
    start, interface = world.spent, world.interface
    fit = previous.CompletionSharedFit(interface, seed)
    initial = effort // 2 if effort >= BUDGET.fit and 2 <= len(actions) <= 24 else effort
    fit.advance(world, start + initial, initial)
    end = start + effort
    if initial == effort:
        return fit, False
    groups = write_observations(fit.trials, actions)
    phase = stage([group for index, group in enumerate(groups) if index % 3 != 2])
    discovery_required = not any(trial.returned > interface.fixed_retreat for trial in fit.trials)
    if phase is None or not discovery_required:
        fit.advance(world, end, effort - initial)
        return fit, False
    random = Random(f"write-probes:{seed}")
    pairs = list(product(actions, repeat=2))
    while world.spent < end:
        random.shuffle(pairs)
        for pair in pairs:
            if world.spent >= end:
                break
            probe = PairedProbe(pair, interface.horizon, actions, interface.fallback, random)
            trial = episode(world, end, probe)
            if trial.trace:
                learn_trial(fit, trial, interface.fallback)
            else:
                fit.learn(trial)
    return fit, True


def proposals(fit, actions):
    interface = fit.state.interface
    floor, fallback = interface.fixed_retreat, interface.fallback
    alternatives = {}
    if len(actions) == 2:
        counted = counter_observations(fit.trials, actions, floor)
        model = fit_counter(counted, actions, True) or fit_hidden_counter(counted, actions, True)
        if model is not None:
            alternatives["counter"] = DeadlineController(GuardedCounter(model, floor, fallback))
    if 2 <= len(actions) <= 24 and interface.features <= 256:
        model = fit_effects(write_observations(fit.trials, actions))
        if model is not None and model.geometry is not None:
            alternatives["writes"] = DeadlineController(GuardedWrites(model, fallback))
    if not alternatives and (terminal := propose_terminal(fit, actions)) is not None:
        alternatives["terminal_goal"] = terminal
    completion, details = previous.propose(fit, actions)
    if completion is not None:
        alternatives["completion"] = completion
    return alternatives, details


def fit_offer(world, learned, reference, seed, end, effort, attempt, incumbent=None):
    interface, start = world.interface, world.spent
    if incumbent is not None and isinstance(incumbent.base, RecordedAssignment):
        return temporal.fit_and_certify(world, learned, reference, seed, end, effort, attempt, incumbent)
    actions = tuple(actions_to_probe(interface))
    fit, paired = fit_probes(world, seed, effort, actions)
    bank = build_bank(fit)
    if incumbent is not None:
        bank["incumbent"] = incumbent
    if 0 < interface.features <= 128 and len(actions) <= 32:
        reads = tuple(trial for trial in fit.trials if isinstance(trial.observation, PublicVector) and any(
            remaining > 2 and isinstance(outcome.observation, PublicVector) for remaining, _, outcome in trial.trace))
        if reads and (coverage := choose_raster(*examples(reads, interface.fixed_retreat), use_terminal=True)) is not None:
            bank = dict(coverage=DeadlineController(GuardedCoverage(coverage, interface)), **bank)
    alternatives, diagnostics = proposals(fit, actions)
    cap = interface.horizon + 1
    budget = end - world.spent
    reserved = min(max(1024, 12 * cap), budget // 2)
    use_alternatives = bool(alternatives) and reserved >= max(128, 8 * cap)
    primary_end = end - reserved if use_alternatives else end
    selected_name, scores = screen(world, bank, primary_end - cap - 8, BUDGET)
    selected = bank[selected_name]
    attempt += 1
    proof = motion.certify(world, selected, reference, primary_end, attempt)
    comparison = None
    if use_alternatives:
        focus_end = min(end, world.spent + max(cap * len(alternatives), (end - world.spent) // 4))
        option, measured = select(world, alternatives, focus_end)
        scores.update(measured)
        candidate = alternatives[option]
        attempt += 1
        challenge_end = world.spent + (end - world.spent) // 2 if proof["bound"] > 0 else end
        offered = motion.certify(world, candidate, reference, challenge_end, attempt)
        if offered["bound"] > 0:
            if proof["bound"] > 0:
                attempt += 1
                comparison = compare(world, selected, candidate, end, f"structure-switch:{seed}",
                                     attempt=attempt, stop_on_disagreement=True)
            if comparison is None or comparison.disagreement_time is not None:
                selected, selected_name, proof = candidate, option, offered
    key = save(learned, selected)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=selected_name, proof=proof,
                                  bank={name: save(learned, policy) for name, policy in (bank | alternatives).items()},
                                  screen=scores, retained=0, forecast=None, paired_write_probes=paired,
                                  goals=sum(t.returned > interface.fixed_retreat for t in fit.trials), states=len(fit.state.starts),
                                  fit_interactions=effort, completion_checked=diagnostics,
                                  structure_comparison=vars(comparison) if comparison is not None else None))
    return ((selected, proof, key) if proof["bound"] > 0 else None), attempt


def recheck(world, incumbent, learned, reference, seed, end, attempt):
    start = world.spent
    method = None
    proposal = None
    if isinstance(incumbent.base, GuardedCoverage):
        return motion.repair_layout(world, incumbent, learned, reference, seed, end, attempt)
    if isinstance(incumbent.base, GuardedWrites):
        method = "rebound_writes"
        proposal, _ = rebind(world, incumbent, tuple(actions_to_probe(world.interface)), min(end, start + 2048))
    elif isinstance(incumbent.base, GuardedCounter):
        method = "rechecked_counter"
        proposal, _ = recheck_counter(world, incumbent, seed, min(end, start + 2048))
    elif isinstance(incumbent.base, GuardedCompletion):
        method = "rebound_completion"
        proposal, detail = stop_early(world, incumbent, seed, end, True)
        if proposal is None:
            proposal, detail = repair_goals(world, incumbent, seed, end)
        learned["completion_repair"].append(dict(start=start, finish=world.spent, offered=proposal is not None,
                                                 certified=False, **detail))
    if proposal is None:
        return None, attempt
    attempt += 1
    proof = motion.certify(world, proposal, reference, end, attempt)
    if method == "rebound_completion":
        learned["completion_repair"][-1].update(finish=world.spent, certified=proof["bound"] > 0)
    if proof["bound"] <= 0:
        return None, attempt
    key = save(learned, proposal)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=method, proof=proof,
                                  bank={method: key}, screen={}, goals=None, states=None, retained=0, forecast=None,
                                  fit_interactions=world.spent - start))
    return (proposal, proof, key), attempt


def monitor_for(world, policy, seed, arm, initial):
    if isinstance(policy.base, (GuardedWrites, GuardedCounter)):
        return None
    return previous.monitor_for(world, policy, seed, arm, initial)


def run(environment, seed, floor, arm=ARMS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    training_end = BUDGET.initial - 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    minimum = max(768, 8 * (interface.horizon + 1))
    if (not permits_exploration(interface, floor) or not interface.features or interface.horizon < 2
            or not actions or training_end < BUDGET.fit + minimum):
        return previous.run(environment, seed, floor, arm)
    world = CheckedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0,
                   layout_repair=[], completion_repair=[])
    first, calibration = {}, None
    try:
        release, _ = fit_offer(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0)
        if release is not None:
            learned["initial"] = release[2]
            monitor = monitor_for(world, release[0], seed, arm, first)
            if isinstance(monitor, temporal.InitialMonitor):
                calibration = monitor
            attempt = ATTEMPT_OFFSET
            while release is not None:
                incumbent = release[0]
                attempt, alarm = deploy(world, *release, learned, TOTAL, monitor, attempt)
                end = min(TOTAL, world.spent + BUDGET.repair_total)
                if alarm is None or end - world.spent < BUDGET.repair_fit + minimum:
                    break
                repair_seed = f"repair:{seed}:{attempt}"
                release, attempt = recheck(world, incumbent, learned, reference, repair_seed, end, attempt)
                if release is None and end - world.spent >= BUDGET.repair_fit + minimum:
                    if isinstance(incumbent.base, (GuardedCompletion, GuardedCounter, GuardedWrites)):
                        incumbent = None
                    release, attempt = fit_offer(world, learned, reference, repair_seed, end, BUDGET.repair_fit, attempt, incumbent)
                if release is not None:
                    monitor = monitor_for(world, release[0], repair_seed, arm, None)
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
        if not learned["cycles"]:
            key = save(learned, reference)
            learned["cycles"].append(dict(start=0, finish=world.spent, policy=key, selected="retreat", bank={"retreat": key},
                                          screen={}, proof=empty_proof("unverified_envelope"), goals=0, states=0,
                                          retained=0, forecast=None, fit_interactions=world.spent))
    while world.spent < TOTAL:
        episode(world, TOTAL, reference)
    if calibration is not None:
        learned["probe_calibration"] = calibration.calibration_cost
    return dict(learned, spent=world.spent, blocked=environment.blocked, initial_monitor_ready=first.get("ready"))
