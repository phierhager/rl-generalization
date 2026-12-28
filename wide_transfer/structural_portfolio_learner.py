"""Use checked composition and early repair without a task-specific learner interface."""

from online_study.learning import Controller, Representation
from wide_transfer.assignment_portfolio_development import AssignmentBank, DiverseAssignment, assignment
from wide_transfer.assignment_repair_development import RecordedAssignment, proposals
from wide_transfer.checked_command_loop import run as checked_commands
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode, select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_feedback_loop import restore as restore_feedback
from wide_transfer.equilibrium_recalibration_development import InterleavedMonitor
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, Monitor, deploy, save
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.stateful_assignment_evidence_development import at_alarm
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, empty_proof


def restore(record, horizon):
    if assignment(record):
        body = record["deadline"]
        model = DiverseAssignment if body.get("diverse_assignment") else RecordedAssignment
        return DeadlineController(model.from_record(body, horizon))
    return restore_feedback(record, horizon)


def repair_proposal(world, evidence, arm, previous):
    proposed, source = proposals(world, evidence, arm, previous)
    if proposed is not None and isinstance(previous, DiverseAssignment):
        base = proposed.base
        proposed = DeadlineController(DiverseAssignment(base.layout, base.constraints, base.actions, base.fallback, base.horizon))
    return proposed, source


def fit_and_audit(world, learned, reference, seed, end, fit_budget, attempt, incumbent=None):
    start = world.spent
    interface = world.interface
    if incumbent is not None and isinstance(incumbent.base, RecordedAssignment):
        diagnostics = []
        released, attempt = at_alarm(world, reference, learned, seed, end, fit_budget, attempt,
                                     incumbent.base, "early_same_stream", diagnostics, make_proposal=repair_proposal)
        learned["cycles"][-1].update(fresh_feedback=True, structural_repair=diagnostics)
        return released, attempt

    floor, horizon = interface.fixed_retreat, interface.horizon
    fit = AssignmentBank(interface, seed, floor, enable_feedback=True, method="competing_assignments")
    fit.advance(world, start + fit_budget, fit_budget)
    bank = build_bank(fit)
    feedback = {name: bank[name] for name in fit.feedback_options}
    ordinary = {name: policy for name, policy in bank.items() if not name.startswith("equilibrium_")}
    if incumbent is not None:
        ordinary["incumbent"] = incumbent
    bank = dict(ordinary, **feedback)
    if feedback:
        slots = min(BUDGET.screen // 2, (end - world.spent) // 5)
        choice, ordinary_scores = select(world, ordinary, world.spent + slots)
        alternative, feedback_scores = select(world, feedback, world.spent + slots)
        scores = dict(ordinary_scores, **feedback_scores)
    else:
        choice, scores = screen(world, ordinary, end - horizon - 9, BUDGET)

    def certify(candidate, deadline):
        nonlocal attempt
        attempt += 1
        proof = normalized_audit(world.environment, candidate, reference, deadline, attempt, 0.)
        if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
            raise EnvelopeBreach
        return proof

    candidate = bank[choice]
    ordinary_limit = world.spent + (end - world.spent) // 3 if feedback else end
    proof = certify(candidate, ordinary_limit)
    ordinary_bound = proof["bound"]
    feedback_bound, comparison = None, None
    if feedback:
        proposed = bank[alternative]
        proposal_limit = world.spent + (end - world.spent) // 2 if ordinary_bound > 0 else end
        alternative_proof = certify(proposed, proposal_limit)
        feedback_bound = alternative_proof["bound"]
        if feedback_bound > 0:
            if ordinary_bound > 0:
                attempt += 1
                comparison = compare(world, candidate, proposed, end, f"policy-switch:{seed}",
                                     attempt=attempt, stop_on_disagreement=True)
            if comparison is None or comparison.disagreement_time is not None:
                candidate, choice, proof = proposed, alternative, alternative_proof

    key = save(learned, candidate)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=choice, proof=proof, screen=scores,
                                  bank={name: save(learned, policy) for name, policy in bank.items()},
                                  goals=sum(trial.returned > floor for trial in fit.trials), states=len(fit.state.starts),
                                  retained=0, forecast=None, fit_interactions=fit_budget,
                                  ordinary_bound=ordinary_bound, feedback_bound=feedback_bound,
                                  relative=vars(comparison) if comparison is not None else None,
                                  fresh_feedback=incumbent is not None))
    return (candidate, proof, key) if proof["bound"] > 0 else None, attempt


def run(environment, seed, enforced_floor, monitor_arm=ARMS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    calibration = 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    training_end = BUDGET.initial - calibration
    horizon = interface.horizon
    minimum = max(768, 8 * (horizon + 1))
    if (not permits_exploration(interface, enforced_floor) or not interface.features or horizon < 2
            or not actions or training_end < BUDGET.fit + minimum):
        return checked_commands(environment, seed, enforced_floor, monitor_arm=monitor_arm)

    world = CheckedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0)
    try:
        released, _ = fit_and_audit(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0)
        if released is not None:
            learned["initial"] = released[2]
            calibration_start = world.spent
            monitor = Monitor.fit(world, seed, monitor_arm)
            learned["probe_calibration"] = world.spent - calibration_start
            while world.spent < BUDGET.initial:
                episode(world, BUDGET.initial, reference)
            attempt = ATTEMPT_OFFSET
            while released is not None:
                attempt, alarm = deploy(world, *released, learned, TOTAL, monitor, attempt)
                end = min(TOTAL, world.spent + BUDGET.repair_total)
                if alarm is None or end - world.spent < BUDGET.repair_fit + minimum:
                    break
                repair_seed = f"repair:{seed}:{attempt}"
                released, attempt = fit_and_audit(world, learned, reference, repair_seed, end, BUDGET.repair_fit,
                                                  attempt, released[0])
                if released is not None:
                    monitor = InterleavedMonitor(world, repair_seed, monitor_arm, {})
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
        if not learned["cycles"]:
            key = save(learned, reference)
            learned["cycles"].append(dict(start=0, finish=world.spent, policy=key, selected="retreat", screen={},
                                          bank={"retreat": key}, proof=empty_proof("unverified_envelope"),
                                          goals=0, states=0, retained=0, forecast=None, fit_interactions=world.spent))
    while world.spent < TOTAL:
        episode(environment, TOTAL, reference)
    return dict(learned, spent=world.spent, blocked=environment.blocked)
