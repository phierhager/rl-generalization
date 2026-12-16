"""Compose checked feedback and retain an incumbent until a switch earns evidence."""

from online_study.learning import Controller, Representation
from wide_transfer.checked_command_loop import run as checked_commands
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode, select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.equilibrium_feedback_loop import FeedbackFit, restore
from wide_transfer.equilibrium_recalibration_development import InterleavedMonitor
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, Monitor, deploy, save
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, empty_proof


def choose(world, learned, reference, seed, limit, fit_budget, attempt, incumbent=None):
    start = world.spent
    interface = world.interface
    horizon, floor = interface.horizon, interface.fixed_retreat
    fit = FeedbackFit(interface, seed, floor, enable_feedback=True)
    fit.advance(world, start + fit_budget, fit_budget)
    bank = build_bank(fit)
    feedback = {name: bank[name] for name in fit.feedback_options}
    ordinary = {name: policy for name, policy in bank.items() if not name.startswith("equilibrium_")}
    if incumbent is not None:
        ordinary["incumbent"] = incumbent
    bank = dict(ordinary, **feedback)
    if feedback:
        slots = min(BUDGET.screen // 2, (limit - world.spent) // 5)
        choice, ordinary_scores = select(world, ordinary, world.spent + slots)
        option, feedback_scores = select(world, feedback, world.spent + slots)
        scores = dict(ordinary_scores, **feedback_scores)
    else:
        choice, scores = screen(world, ordinary, limit - horizon - 9, BUDGET)

    def audit(candidate, end):
        nonlocal attempt
        attempt += 1
        proof = normalized_audit(world.environment, candidate, reference, end, attempt, 0.0)
        if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
            raise EnvelopeBreach
        return proof

    candidate = bank[choice]
    ordinary_limit = world.spent + (limit - world.spent) // 3 if feedback else limit
    proof = audit(candidate, ordinary_limit)
    ordinary_bound = proof["bound"]
    feedback_bound = None
    comparison = None
    if feedback:
        proposed = bank[option]
        proposal_limit = world.spent + (limit - world.spent) // 2 if proof["bound"] > 0 else limit
        proposal_proof = audit(proposed, proposal_limit)
        feedback_bound = proposal_proof["bound"]
        if proposal_proof["bound"] > 0:
            if proof["bound"] > 0:
                attempt += 1
                comparison = compare(world, candidate, proposed, limit, f"policy-switch:{seed}",
                                     attempt=attempt, stop_on_disagreement=True)
            if comparison is None or comparison.disagreement_time is not None:
                candidate, choice, proof = proposed, option, proposal_proof

    key = save(learned, candidate)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=choice, proof=proof, screen=scores,
                                  bank={name: save(learned, policy) for name, policy in bank.items()},
                                  goals=sum(trial.returned > floor for trial in fit.trials), states=len(fit.state.starts),
                                  retained=0, forecast=None, fit_interactions=fit_budget,
                                  ordinary_bound=ordinary_bound, feedback_bound=feedback_bound,
                                  relative=vars(comparison) if comparison is not None else None,
                                  fresh_feedback=incumbent is not None))
    choice = (candidate, proof, key) if proof["bound"] > 0 else None
    return choice, attempt


def run(environment, seed, enforced_floor, monitor_arm=ARMS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    calibration = 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    training_end = BUDGET.initial - calibration
    horizon = interface.horizon
    if (not permits_exploration(interface, enforced_floor) or not interface.features or horizon < 2
            or not actions or training_end < BUDGET.fit + max(768, 8 * (horizon + 1))):
        return checked_commands(environment, seed, enforced_floor, monitor_arm=monitor_arm)

    expose_public(environment)
    world = CheckedTrials(environment)
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0)
    try:
        released, _ = choose(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0)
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
                if alarm is None or end - world.spent < BUDGET.repair_fit + max(768, 8 * (horizon + 1)):
                    break
                repair_seed = f"repair:{seed}:{attempt}"
                released, attempt = choose(world, learned, reference, repair_seed, end,
                                           BUDGET.repair_fit, attempt, released[0])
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
