"""Offer checked geometric coverage alongside the temporal proposal bank."""

from online_study.learning import Controller, Representation
from wide_transfer.assignment_repair_development import RecordedAssignment
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode, select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_recalibration_development import InterleavedMonitor
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, deploy, save
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.raster_effects import choose_raster
from wide_transfer.raster_effects_development import examples
from wide_transfer.raster_repair_development import REPAIR_FIT, repair_options
from wide_transfer.raster_transport import GuardedCoverage, restore as restore_coverage
from wide_transfer.reused_feedback_probes_development import SharedProbeFit
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer import temporal_portfolio_learner as temporal
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, empty_proof


def coverage(record):
    return (record or {}).get("deadline", {}).get("raster_coverage") is not None


def restore(record, interface):
    return restore_coverage(record, interface) if coverage(record) else temporal.restore(record, interface.horizon)


def certify(world, candidate, reference, end, attempt):
    proof = normalized_audit(world.environment, candidate, reference, end, attempt, 0.)
    if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
        raise EnvelopeBreach
    return proof


def fit_and_certify(world, learned, reference, seed, end, effort, attempt, incumbent=None):
    interface = world.interface
    if incumbent is not None and isinstance(incumbent.base, RecordedAssignment):
        return temporal.fit_and_certify(world, learned, reference, seed, end, effort, attempt, incumbent)

    start, horizon = world.spent, interface.horizon
    floor = interface.fixed_retreat
    fit = SharedProbeFit(interface, seed, floor, True, "competing_assignments", "history_portfolio")
    fit.advance(world, start + effort, effort)
    offers = build_bank(fit)
    continuous = {name: offers[name] for name in fit.feedback_options}
    ordinary = {name: proposal for name, proposal in offers.items() if not name.startswith("equilibrium_")}
    if incumbent is not None:
        ordinary["incumbent"] = incumbent
    reads = tuple(trial for trial in fit.trials if isinstance(trial.observation, PublicVector) and any(
        remaining > 2 and isinstance(outcome.observation, PublicVector) for remaining, _, outcome in trial.trace))
    if reads and 0 < interface.features <= 128 and len(actions_to_probe(interface)) <= 32:
        observed = examples(reads, floor)
        model = choose_raster(*observed, use_terminal=True)
        if model is not None:
            ordinary = dict(coverage=DeadlineController(GuardedCoverage(model, interface)), **ordinary)
    bank = dict(ordinary, **continuous)

    if continuous:
        budget = min(BUDGET.screen // 2, (end - world.spent) // 5)
        choice, pooled = select(world, ordinary, world.spent + budget)
        substitute, alternate = select(world, continuous, world.spent + budget)
        scores = dict(pooled, **alternate)
    else:
        choice, scores = screen(world, ordinary, end - horizon - 9, BUDGET)
    candidate = bank[choice]
    initial_end = world.spent + (end - world.spent) // 3 if continuous else end
    attempt += 1
    proof = certify(world, candidate, reference, initial_end, attempt)
    initial_bound, feedback_bound, relative = proof["bound"], None, None
    if continuous:
        challenger = bank[substitute]
        attempt += 1
        cutoff = world.spent + (end - world.spent) // 2 if initial_bound > 0 else end
        other = certify(world, challenger, reference, cutoff, attempt)
        feedback_bound = other["bound"]
        if feedback_bound > 0:
            if initial_bound > 0:
                attempt += 1
                relative = compare(world, candidate, challenger, end, f"policy-switch:{seed}", attempt=attempt,
                                   stop_on_disagreement=True)
            if relative is None or relative.disagreement_time is not None:
                candidate, choice, proof = challenger, substitute, other
    key = save(learned, candidate)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=choice, proof=proof, screen=scores,
                                  bank={name: save(learned, option) for name, option in bank.items()}, retained=0, forecast=None,
                                  goals=sum(trial.returned > floor for trial in fit.trials), states=len(fit.state.starts),
                                  fit_interactions=effort, ordinary_bound=initial_bound, feedback_bound=feedback_bound,
                                  relative=vars(relative) if relative else None, fresh_feedback=incumbent is not None))
    return (candidate, proof, key) if proof["bound"] > 0 else None, attempt


def repair_layout(world, incumbent, learned, reference, seed, end, attempt):
    start = world.spent
    if end - start < REPAIR_FIT + 256:
        return None, attempt
    for layout, identified, compatible, cutoff in repair_options(world, seed, "retain_early", incumbent.base.raster, end):
        sampled = world.spent
        proof = empty_proof("unchecked_layout")
        offered = None
        if layout is not None:
            offered = DeadlineController(GuardedCoverage(layout, world.interface))
            attempt += 1
            proof = certify(world, offered, reference, cutoff, attempt)
        learned["layout_repair"].append(dict(start=start, sampled=sampled, finish=world.spent, identified=identified,
                                             compatible=compatible, offered=offered is not None, certified=proof["bound"] > 0))
        if proof["bound"] > 0:
            key = save(learned, offered)
            learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected="retained_layout", proof=proof,
                                          bank={"retained_layout": key}, screen={}, goals=None, states=None, retained=identified,
                                          forecast=None, fit_interactions=sampled - start, fresh_feedback=False))
            return (offered, proof, key), attempt
    return None, attempt


def run(environment, seed, enforced_floor, monitor_arm=ARMS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    calibration = 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    training_end = BUDGET.initial - calibration
    minimum = max(768, 8 * (interface.horizon + 1))
    if (not permits_exploration(interface, enforced_floor) or not interface.features or interface.horizon < 2
            or not actions or training_end < BUDGET.fit + minimum):
        return temporal.run(environment, seed, enforced_floor, monitor_arm)

    world = CheckedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0, layout_repair=[])
    initial_monitor = {}
    calibrator = None
    try:
        released, _ = fit_and_certify(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0)
        if released is not None:
            learned["initial"] = released[2]
            monitor = None
            if not isinstance(released[0].base, GuardedCoverage):
                calibrator = monitor = temporal.InitialMonitor(world, seed, monitor_arm, initial_monitor)
            attempt = ATTEMPT_OFFSET
            while released is not None:
                incumbent = released[0]
                attempt, alarm = deploy(world, *released, learned, TOTAL, monitor, attempt)
                end = min(TOTAL, world.spent + BUDGET.repair_total)
                if alarm is None or end - world.spent < BUDGET.repair_fit + minimum:
                    break
                repair_seed = f"repair:{seed}:{attempt}"
                released = None
                if isinstance(incumbent.base, GuardedCoverage):
                    released, attempt = repair_layout(world, incumbent, learned, reference, repair_seed, end, attempt)
                if released is None and end - world.spent >= BUDGET.repair_fit + minimum:
                    released, attempt = fit_and_certify(world, learned, reference, repair_seed, end, BUDGET.repair_fit, attempt, incumbent)
                if released is not None:
                    monitor = (None if isinstance(released[0].base, GuardedCoverage)
                               else InterleavedMonitor(world, repair_seed, monitor_arm, {}))
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
        if not learned["cycles"]:
            key = save(learned, reference)
            learned["cycles"].append(dict(start=0, finish=world.spent, policy=key, selected="retreat", screen={},
                                          bank={"retreat": key}, proof=empty_proof("unverified_envelope"),
                                          goals=0, states=0, retained=0, forecast=None, fit_interactions=world.spent))
    while world.spent < TOTAL:
        episode(world, TOTAL, reference)
    if calibrator is not None:
        learned["probe_calibration"] = calibrator.calibration_cost
    return dict(learned, spent=world.spent, blocked=environment.blocked, initial_monitor_ready=initial_monitor.get("ready"))
