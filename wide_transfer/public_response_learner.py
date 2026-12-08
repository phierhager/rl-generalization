"""Offer feedback inferred from public responses through checked policy release."""

from online_study.learning import Controller, Representation
from wide_transfer import adaptive_structure_learner as structure
from wide_transfer import motion_portfolio_learner as motion
from wide_transfer import temporal_portfolio_learner as temporal
from wide_transfer.assignment_repair_development import RecordedAssignment
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode, select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.guarded_completion import GuardedCompletion
from wide_transfer.guarded_counter import GuardedCounter
from wide_transfer.guarded_writes import GuardedWrites
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, deploy, save
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.public_response_fit import balanced_probes, candidates, select_response
from wide_transfer.public_response_policy import KEY, RecordedResponse
from wide_transfer.raster_effects import choose_raster
from wide_transfer.raster_effects_development import examples
from wide_transfer.raster_transport import GuardedCoverage
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, empty_proof


def kind(record):
    return KEY if KEY in (record or {}).get("deadline", {}) else None


def restore(record, interface):
    if kind(record):
        return RecordedResponse.restore(record["deadline"])
    return structure.restore(record, interface)


def fit_offer(world, learned, reference, seed, end, effort, attempt, incumbent=None):
    interface, start = world.interface, world.spent
    if incumbent is not None and isinstance(incumbent.base, RecordedAssignment):
        return structure.fit_offer(world, learned, reference, seed, end, effort, attempt, incumbent)
    actions = tuple(actions_to_probe(interface))
    fit, paired = structure.fit_probes(world, seed, effort, actions)
    cap, budget = interface.horizon + 1, end - world.spent
    evidence = max(1536, 18 * cap)
    windows, cost, extra = {}, None, 0
    if fit.probes and budget >= evidence:
        windows, cost = candidates(fit.probes, interface, actions)
        if not windows:
            start_extra = world.spent
            probes = balanced_probes(world, fit, actions, seed, end - evidence)
            extra = world.spent - start_extra
            if probes:
                windows, cost = candidates(probes, interface, actions)
    bank = build_bank(fit)
    if incumbent is not None:
        bank["incumbent"] = incumbent
    if 0 < interface.features <= 128 and len(actions) <= 32:
        reads = tuple(trial for trial in fit.trials if isinstance(trial.observation, PublicVector) and any(
            remaining > 2 and isinstance(outcome.observation, PublicVector) for remaining, _, outcome in trial.trace))
        if reads and (coverage := choose_raster(*examples(reads, interface.fixed_retreat), use_terminal=True)) is not None:
            bank = dict(coverage=DeadlineController(GuardedCoverage(coverage, interface)), **bank)
    alternatives, diagnostics = structure.proposals(fit, actions)
    window = None
    if windows:
        shortlist_end = world.spent + min(1008, (end - world.spent) // 6)
        window = select_response(world, windows, cost, shortlist_end)
        if window is not None:
            alternatives[window] = windows[window][0]
    budget = end - world.spent
    reserve = max(2048, 24 * cap) if window else max(1024, 12 * cap)
    reserved = min(reserve, budget // 2)
    use_alternatives = bool(alternatives) and reserved >= max(128, 8 * cap)
    primary_end = end - reserved if use_alternatives else end
    selected_name, scores = screen(world, bank, primary_end - cap - 8, BUDGET)
    selected = bank[selected_name]
    attempt += 1
    proof = motion.certify(world, selected, reference, primary_end, attempt)
    comparison, proposed_bound = None, None
    if use_alternatives:
        focus_end = min(end, world.spent + max(cap * len(alternatives), (end - world.spent) // 4))
        option, measured = select(world, alternatives, focus_end)
        scores.update(measured)
        candidate = alternatives[option]
        attempt += 1
        challenge_end = world.spent + (end - world.spent) // 2 if proof["bound"] > 0 else end
        offered = motion.certify(world, candidate, reference, challenge_end, attempt)
        proposed_bound = offered["bound"]
        if proposed_bound > 0:
            if proof["bound"] > 0:
                attempt += 1
                comparison = compare(world, selected, candidate, end, f"structure-switch:{seed}",
                                     attempt=attempt, stop_on_disagreement=True)
                if comparison.paid_losses:
                    raise EnvelopeBreach
            if comparison is None or comparison.disagreement_time is not None:
                selected, selected_name, proof = candidate, option, offered
    key = save(learned, selected)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=selected_name, proof=proof,
                                  bank={name: save(learned, policy) for name, policy in (bank | alternatives).items()},
                                  screen=scores, retained=0, forecast=None, paired_write_probes=paired,
                                  goals=sum(t.returned > interface.fixed_retreat for t in fit.trials), states=len(fit.state.starts),
                                  fit_interactions=effort + extra, completion_checked=diagnostics, response_windows=len(windows),
                                  response_probe_interactions=extra,
                                  response_offered=window, proposed_bound=proposed_bound,
                                  structure_comparison=vars(comparison) if comparison is not None else None))
    return ((selected, proof, key) if proof["bound"] > 0 else None), attempt


def run(environment, seed, floor, arm=ARMS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    training_end = BUDGET.initial - 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    minimum = max(768, 8 * (interface.horizon + 1))
    if (not permits_exploration(interface, floor) or not 0 < interface.features <= 256 or interface.horizon < 12
            or not 2 <= len(actions) <= 20 or training_end < BUDGET.fit + minimum):
        return structure.run(environment, seed, floor, arm)

    world = CheckedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0,
                   layout_repair=[], completion_repair=[])
    first, calibration = {}, None
    try:
        release, _ = fit_offer(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0)
        if release is not None:
            learned["initial"] = release[2]
            monitor = structure.monitor_for(world, release[0], seed, arm, first)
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
                release, attempt = structure.recheck(world, incumbent, learned, reference, repair_seed, end, attempt)
                if release is None and end - world.spent >= BUDGET.repair_fit + minimum:
                    if isinstance(incumbent.base, (GuardedCompletion, GuardedCounter, GuardedWrites)):
                        incumbent = None
                    release, attempt = fit_offer(world, learned, reference, repair_seed, end, BUDGET.repair_fit, attempt, incumbent)
                if release is not None:
                    monitor = structure.monitor_for(world, release[0], repair_seed, arm, None)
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
