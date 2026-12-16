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


def response_challenge(world, fit, actions, reference, seed, end, attempt, incumbent, proof):
    start, interface = world.spent, world.interface
    cap, budget = interface.horizon + 1, end - start
    bank, scores = {}, {}
    info = dict(response_windows=0, response_probe_interactions=0, response_offered=None, response_bound=None,
                response_comparison=None)
    if not fit.probes or budget < max(1536, 18 * cap):
        return None, attempt, bank, scores, info
    pool, cost = candidates(fit.probes, interface, actions)
    if not pool or proof["bound"] <= 0:
        probes = balanced_probes(world, actions, seed, start + min(3072, budget // 2))
        if probes:
            refreshed, checked_cost = candidates([*fit.probes, *probes], interface, actions)
            if refreshed:
                pool, cost = refreshed, checked_cost
    info.update(response_windows=len(pool), response_probe_interactions=world.spent - start)
    short_end = world.spent + min(1344, (end - world.spent) // 2)
    shortlist = select_response(world, pool, cost, short_end)
    if not shortlist:
        return None, attempt, bank, scores, info
    bank = {name: pool[name][0] for name in shortlist}
    screen_end = world.spent + min(6 * len(bank) * cap, (end - world.spent) // 3)
    choice, scores = select(world, bank, screen_end)
    picked = bank[choice]
    info["response_offered"] = choice
    attempt += 1
    challenge_end = world.spent + (end - world.spent) // 2 if proof["bound"] > 0 else end
    offered = motion.certify(world, picked, reference, challenge_end, attempt)
    info["response_bound"] = offered["bound"]
    if offered["bound"] <= 0:
        return None, attempt, bank, scores, info
    if proof["bound"] > 0:
        attempt += 1
        evidence = compare(world, incumbent, picked, end, f"public-response-switch:{seed}", attempt=attempt,
                           stop_on_disagreement=True)
        info["response_comparison"] = vars(evidence)
        if evidence.paid_losses:
            raise EnvelopeBreach
        if evidence.disagreement_time is None:
            return None, attempt, bank, scores, info
    return (choice, picked, offered), attempt, bank, scores, info


def fit_offer(world, learned, reference, seed, end, effort, attempt, incumbent=None, response_end=None):
    interface, start = world.interface, world.spent
    if incumbent is not None and isinstance(incumbent.base, RecordedAssignment):
        return structure.fit_offer(world, learned, reference, seed, end, effort, attempt, incumbent)
    actions = tuple(actions_to_probe(interface))
    fit, paired = structure.fit_probes(world, seed, effort, actions)
    bank = build_bank(fit)
    if incumbent is not None:
        bank["incumbent"] = incumbent
    if 0 < interface.features <= 128 and len(actions) <= 32:
        reads = tuple(trial for trial in fit.trials if isinstance(trial.observation, PublicVector) and any(
            remaining > 2 and isinstance(outcome.observation, PublicVector) for remaining, _, outcome in trial.trace))
        if reads and (coverage := choose_raster(*examples(reads, interface.fixed_retreat), use_terminal=True)) is not None:
            bank = dict(coverage=DeadlineController(GuardedCoverage(coverage, interface)), **bank)
    alternatives, diagnostics = structure.proposals(fit, actions)
    cap, budget = interface.horizon + 1, end - world.spent
    reserved = min(max(1024, 12 * cap), budget // 2)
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
    check_end = response_end if proof["bound"] <= 0 and response_end is not None else end
    replacement, attempt, feedback, measured, response = response_challenge(
        world, fit, actions, reference, seed, check_end, attempt, selected, proof)
    if replacement is not None:
        selected_name, selected, proof = replacement
    scores.update(measured)
    key = save(learned, selected)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=selected_name, proof=proof,
                                  bank={name: save(learned, policy) for name, policy in (bank | alternatives | feedback).items()},
                                  screen=scores, retained=0, forecast=None, paired_write_probes=paired,
                                  goals=sum(t.returned > interface.fixed_retreat for t in fit.trials), states=len(fit.state.starts),
                                  fit_interactions=effort + response["response_probe_interactions"],
                                  completion_checked=diagnostics, proposed_bound=proposed_bound, **response,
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
        release, _ = fit_offer(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0,
                               response_end=BUDGET.initial)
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
