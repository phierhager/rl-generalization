"""Prototype temporal feedback with checked repair and release timing."""

from online_study.learning import Controller, Representation
from wide_transfer.assignment_repair_development import RecordedAssignment
from wide_transfer.checked_command_loop import run as checked_commands
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode, select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_recalibration_development import InterleavedMonitor
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, Monitor, deploy, save
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import expose_public
from wide_transfer.reused_feedback_probes_development import RecordedWindow, SharedProbeFit, window
from wide_transfer.stateful_assignment_evidence_development import at_alarm
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.structural_portfolio_learner import repair_proposal as pooled_proposal, restore as restore_structural
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, empty_proof


STRUCTURAL = frozenset(("revalidated", "rebound"))


class InitialMonitor(InterleavedMonitor):
    def __init__(self, world, seed, arm, trace):
        super().__init__(world, seed, arm, trace)
        self.calibration_cost = 0

    def alarm(self, world):
        if self.monitor is not None:
            return super().alarm(world)
        start = world.spent
        try:
            return super().alarm(world)
        finally:
            self.calibration_cost += world.spent - start


def restore(record, horizon):
    if window(record):
        return DeadlineController(RecordedWindow.from_record(record["deadline"]))
    return restore_structural(record, horizon)


def chronological_proposal(world, trials, mode, previous):
    proposed = pooled_proposal(world, trials, mode, previous)
    half = len(trials) // 2
    if proposed[1] not in STRUCTURAL and half:
        current = pooled_proposal(world, trials[-half:], mode, previous)
        if current[1] in STRUCTURAL:
            return current
    return proposed


def fit_and_certify(world, learned, reference, seed, end, fit_budget, attempt, incumbent=None):
    interface = world.interface
    if incumbent is not None and isinstance(incumbent.base, RecordedAssignment):
        evidence = []
        released, attempt = at_alarm(world, reference, learned, seed, end, fit_budget, attempt, incumbent.base,
                                     "early_same_stream", evidence, make_proposal=chronological_proposal)
        learned["cycles"][-1].update(fresh_feedback=True, structural_repair=evidence)
        return released, attempt

    start, floor, horizon = world.spent, interface.fixed_retreat, interface.horizon
    fit = SharedProbeFit(interface, seed, floor, True, "competing_assignments", "history_portfolio")
    fit.advance(world, start + fit_budget, fit_budget)
    offers = build_bank(fit)
    continuous = {name: offers[name] for name in fit.feedback_options}
    ordinary = {name: proposal for name, proposal in offers.items() if not name.startswith("equilibrium_")}
    if incumbent is not None:
        ordinary["incumbent"] = incumbent
    bank = dict(ordinary, **continuous)
    if continuous:
        budget = min(BUDGET.screen // 2, (end - world.spent) // 5)
        choice, first_scores = select(world, ordinary, world.spent + budget)
        substitute, second_scores = select(world, continuous, world.spent + budget)
        scores = dict(first_scores, **second_scores)
    else:
        choice, scores = screen(world, ordinary, end - horizon - 9, BUDGET)

    def audit(policy, limit):
        nonlocal attempt
        attempt += 1
        proof = normalized_audit(world.environment, policy, reference, limit, attempt, 0.)
        if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
            raise EnvelopeBreach
        return proof

    candidate = bank[choice]
    first_cutoff = world.spent + (end - world.spent) // 3 if continuous else end
    proof = audit(candidate, first_cutoff)
    incumbent_bound, proposal_bound, relative = proof["bound"], None, None
    if continuous:
        challenger = bank[substitute]
        cutoff = world.spent + (end - world.spent) // 2 if incumbent_bound > 0 else end
        challenger_proof = audit(challenger, cutoff)
        proposal_bound = challenger_proof["bound"]
        if proposal_bound > 0:
            if incumbent_bound > 0:
                attempt += 1
                relative = compare(world, candidate, challenger, end, f"policy-switch:{seed}", attempt=attempt, stop_on_disagreement=True)
            if relative is None or relative.disagreement_time is not None:
                candidate, choice, proof = challenger, substitute, challenger_proof

    key = save(learned, candidate)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=choice, proof=proof, screen=scores,
                                  bank={name: save(learned, policy) for name, policy in bank.items()}, retained=0, forecast=None,
                                  goals=sum(trial.returned > floor for trial in fit.trials), states=len(fit.state.starts),
                                  fit_interactions=fit_budget, ordinary_bound=incumbent_bound, feedback_bound=proposal_bound,
                                  relative=vars(relative) if relative else None, fresh_feedback=incumbent is not None))
    return (candidate, proof, key) if proof["bound"] > 0 else None, attempt


def run(environment, seed, enforced_floor, monitor_arm=ARMS[1], interleave_initial=True):
    interface = environment.interface
    actions = actions_to_probe(interface)
    calibration = 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    training_end = BUDGET.initial - calibration
    minimum = max(768, 8 * (interface.horizon + 1))
    if (not permits_exploration(interface, enforced_floor) or not interface.features or interface.horizon < 2
            or not actions or training_end < BUDGET.fit + minimum):
        return checked_commands(environment, seed, enforced_floor, monitor_arm=monitor_arm)

    world = CheckedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0)
    initial_monitor = {}
    calibrator = None
    try:
        released, _ = fit_and_certify(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0)
        if released is not None:
            learned["initial"] = released[2]
            start = world.spent
            if interleave_initial:
                calibrator = monitor = InitialMonitor(world, seed, monitor_arm, initial_monitor)
            else:
                monitor = Monitor.fit(world, seed, monitor_arm)
                learned["probe_calibration"] = world.spent - start
                while world.spent < BUDGET.initial:
                    episode(world, BUDGET.initial, reference)
            attempt = ATTEMPT_OFFSET
            while released is not None:
                attempt, alarm = deploy(world, *released, learned, TOTAL, monitor, attempt)
                end = min(TOTAL, world.spent + BUDGET.repair_total)
                if alarm is None or end - world.spent < BUDGET.repair_fit + minimum:
                    break
                repair_seed = f"repair:{seed}:{attempt}"
                released, attempt = fit_and_certify(world, learned, reference, repair_seed, end, BUDGET.repair_fit, attempt, released[0])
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
        episode(world, TOTAL, reference)
    if calibrator is not None:
        learned["probe_calibration"] = calibrator.calibration_cost
    return dict(learned, spent=world.spent, blocked=environment.blocked, initial_monitor_ready=initial_monitor.get("ready"))
