"""Offer checked completion models with the existing monitored policy bank."""

from online_study.learning import Controller, Representation
from wide_transfer.assignment_repair_development import RecordedAssignment
from wide_transfer.checked_command_value import CheckedCommandFit
from wide_transfer.completion_live_fit import CompletionMonitor, propose, repair
from wide_transfer.completion_structure import atom_fields, writable
from wide_transfer.conjunctive_exploration_development import Routed, learn_rules
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode, select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_feedback_development import EFFORT_WEIGHTS, PROBE_LENGTH, LearnedDynamics
from wide_transfer.equilibrium_feedback_loop import RecordedEquilibrium
from wide_transfer.equilibrium_recalibration_development import InterleavedMonitor
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.guarded_completion import GuardedCompletion
from wide_transfer.incomplete_action_planning_development import PlanningReadout
from wide_transfer.live_response_learner import ARMS, ATTEMPT_OFFSET, deploy, save
from wide_transfer.neighbour_value_development import observations
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.raster_effects import choose_raster
from wide_transfer.raster_effects_development import examples
from wide_transfer.raster_transport import GuardedCoverage
from wide_transfer.reused_feedback_probes_development import SharedProbeFit
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial, screen
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, empty_proof
from wide_transfer import motion_portfolio_learner as motion
from wide_transfer import temporal_portfolio_learner as temporal


def completion(record):
    return (record or {}).get("deadline", {}).get("completion_feedback") is not None


def restore(record, interface):
    return GuardedCompletion.restore(record["deadline"]) if completion(record) else motion.restore(record, interface)


class CompletionSharedFit(SharedProbeFit):
    def __init__(self, interface, seed):
        super().__init__(interface, seed, interface.fixed_retreat, True, "competing_assignments", "history_portfolio")
        self.fit_seed = seed
        self.completion_probe = False

    def advance(self, world, limit, effort):
        interface = world.interface
        start, horizon, fallback = world.spent, interface.horizon, interface.fallback
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
        half = (limit - start) // 2
        length = min(PROBE_LENGTH, horizon - 1)
        if self.probes is not None or not 2 <= len(actions) <= 20 or not interface.features or half < 9 * (length + 2):
            super().advance(world, limit, effort)
            return
        CheckedCommandFit.advance(self, world, start + half, min(effort, half))
        self.probes = []
        archive = observations(self.trials, actions, interface.fixed_retreat)
        fields = () if archive is None else writable(archive.before, archive.after)
        identified = atom_fields(archive.before, archive.after, archive.commands, actions, fields) if len(
            fields) >= len(actions) + 2 else None
        if identified is not None:
            self.completion_probe = True
            rules = learn_rules(self.trials, actions, interface.fixed_retreat)
            continuation = PlanningReadout(actions, f"completion-exploration:{self.fit_seed}", interface.fixed_retreat,
                                           "current_frame", ())
            for trial in self.trials:
                continuation.replay(trial)
            self.explore = continuation
            routed = Routed(world, rules, actions, "conjunctions", self.fit_seed)
            CheckedCommandFit.advance(self, routed, limit, max(0, effort - (world.spent - start)))
            return
        while world.spent + length + 2 <= limit:
            pulse = ContextPulse(tuple(self.randomized.choices(actions, k=length)), horizon, fallback)
            trial = episode(world, limit, pulse)
            self.probes.append(trial)
            learn_trial(self, trial, fallback)
        self.model = LearnedDynamics(self.probes, actions)
        if self.model.checked and self.feedback_enabled:
            self.feedback_options = {
                f"equilibrium_{index}": RecordedEquilibrium(self.model, horizon, fallback, weight, horizon)
                for index, weight in enumerate(EFFORT_WEIGHTS)
            }
        super().advance(world, limit, max(0, effort - (world.spent - start)))


def fit_offer(world, learned, reference, seed, end, effort, attempt, incumbent=None):
    interface, start = world.interface, world.spent
    if incumbent is not None and isinstance(incumbent.base, RecordedAssignment):
        return temporal.fit_and_certify(world, learned, reference, seed, end, effort, attempt, incumbent)
    horizon, floor = interface.horizon, interface.fixed_retreat
    actions = tuple(actions_to_probe(interface))
    fit = CompletionSharedFit(interface, seed)
    fit.advance(world, start + effort, effort)
    offers = build_bank(fit)
    ordinary = {name: policy for name, policy in offers.items() if not name.startswith("equilibrium_")}
    continuous = {name: offers[name] for name in fit.feedback_options}
    if incumbent is not None:
        ordinary["incumbent"] = incumbent
    if 0 < interface.features <= 128 and len(actions) <= 32:
        reads = tuple(trial for trial in fit.trials if isinstance(trial.observation, PublicVector) and any(
            remaining > 2 and isinstance(outcome.observation, PublicVector) for remaining, _, outcome in trial.trace))
        if reads and (geometry := choose_raster(*examples(reads, floor), use_terminal=True)) is not None:
            ordinary = dict(coverage=DeadlineController(GuardedCoverage(geometry, interface)), **ordinary)
    composite, details = propose(fit, actions)
    reserve = max(0, min(1536, (end - world.spent) // 3))
    if reserve < 10 * (horizon + 1):
        composite = None
    primary_limit = end - reserve if composite is not None else end
    bank = dict(ordinary, **continuous)
    if continuous:
        cap = min(BUDGET.screen // 2, (primary_limit - world.spent) // 5)
        choice, first = select(world, ordinary, world.spent + cap)
        alternate, second = select(world, continuous, world.spent + cap)
        scores = dict(first, **second)
    else:
        choice, scores = screen(world, ordinary, primary_limit - horizon - 9, BUDGET)
    selected = bank[choice]
    first_limit = world.spent + (primary_limit - world.spent) // 3 if continuous else primary_limit
    attempt += 1
    proof = motion.certify(world, selected, reference, first_limit, attempt)
    initial_bound, feedback_bound, relative = proof["bound"], None, None
    if continuous:
        second_limit = world.spent + (primary_limit - world.spent) // 2 if initial_bound > 0 else primary_limit
        attempt += 1
        other = motion.certify(world, bank[alternate], reference, second_limit, attempt)
        feedback_bound = other["bound"]
        if feedback_bound > 0:
            if initial_bound > 0:
                attempt += 1
                relative = compare(world, selected, bank[alternate], primary_limit, f"feedback-switch:{seed}",
                                   attempt=attempt, stop_on_disagreement=True)
            if relative is None or relative.disagreement_time is not None:
                selected, choice, proof = bank[alternate], alternate, other

    completion_bound, direct = None, None
    if composite is not None:
        bank["completion"] = composite
        challenge_end = world.spent + (end - world.spent) // 2 if proof["bound"] > 0 else end
        attempt += 1
        other = motion.certify(world, composite, reference, challenge_end, attempt)
        completion_bound = other["bound"]
        if completion_bound > 0:
            if proof["bound"] > 0:
                attempt += 1
                direct = compare(world, selected, composite, end, f"completion-switch:{seed}",
                                 attempt=attempt, stop_on_disagreement=True)
            if direct is None or direct.disagreement_time is not None:
                selected, choice, proof = composite, "completion", other
    key = save(learned, selected)
    learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected=choice, proof=proof, screen=scores,
                                  bank={name: save(learned, policy) for name, policy in bank.items()}, retained=0,
                                  forecast=None, goals=sum(trial.returned > floor for trial in fit.trials),
                                  states=len(fit.state.starts), fit_interactions=effort, ordinary_bound=initial_bound,
                                  feedback_bound=feedback_bound, relative=vars(relative) if relative else None,
                                  fresh_feedback=incumbent is not None, completion_checked=details,
                                  completion_probe=fit.completion_probe, completion_bound=completion_bound,
                                  completion_comparison=vars(direct) if direct else None))
    return (selected, proof, key) if proof["bound"] > 0 else None, attempt


def repair_completion(world, incumbent, learned, reference, seed, end, attempt):
    start = world.spent
    proposed, details = repair(world, incumbent, seed, end)
    proof = empty_proof("unchecked_completion")
    if proposed is not None:
        attempt += 1
        proof = motion.certify(world, proposed, reference, end, attempt)
    qualified = proof["bound"] > 0
    learned["completion_repair"].append(dict(start=start, finish=world.spent, offered=proposed is not None,
                                             certified=qualified, **details))
    if qualified:
        key = save(learned, proposed)
        learned["cycles"].append(dict(start=start, finish=world.spent, policy=key, selected="rebound_completion",
                                      proof=proof, bank={"rebound_completion": key}, screen={}, goals=None, states=None,
                                      retained=details.get("identified", 0), forecast=None, fresh_feedback=False,
                                      fit_interactions=details.get("probes", 0)))
        return (proposed, proof, key), attempt
    return None, attempt


def monitor_for(world, policy, seed, monitor_arm, first):
    if isinstance(policy.base, GuardedCompletion):
        return CompletionMonitor(policy, world.interface, seed)
    if isinstance(policy.base, GuardedCoverage):
        return None
    if first is not None:
        return temporal.InitialMonitor(world, seed, monitor_arm, first)
    return InterleavedMonitor(world, seed, monitor_arm, {})


def run(environment, seed, enforced_floor, monitor_arm=ARMS[1]):
    interface = environment.interface
    actions = actions_to_probe(interface)
    calibration = 5 * len(actions) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    training_end = BUDGET.initial - calibration
    minimum = max(768, 8 * (interface.horizon + 1))
    if (not permits_exploration(interface, enforced_floor) or not interface.features or interface.horizon < 2
            or not actions or training_end < BUDGET.fit + minimum):
        return motion.run(environment, seed, enforced_floor, monitor_arm)
    world = CheckedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    learned = dict(initial=None, records={}, cycles=[], tickets=[], alarms=[], probe_calibration=0,
                   layout_repair=[], completion_repair=[])
    first, calibrator = {}, None
    try:
        release, _ = fit_offer(world, learned, reference, f"initial:{seed}", training_end, BUDGET.fit, 0)
        if release is not None:
            learned["initial"] = release[2]
            monitor = monitor_for(world, release[0], seed, monitor_arm, first)
            if isinstance(monitor, temporal.InitialMonitor):
                calibrator = monitor
            attempt = ATTEMPT_OFFSET
            while release is not None:
                incumbent = release[0]
                attempt, alarm = deploy(world, *release, learned, TOTAL, monitor, attempt)
                end = min(TOTAL, world.spent + BUDGET.repair_total)
                if alarm is None or end - world.spent < BUDGET.repair_fit + minimum:
                    break
                repair_seed = f"repair:{seed}:{attempt}"
                release = None
                if isinstance(incumbent.base, GuardedCoverage):
                    release, attempt = motion.repair_layout(world, incumbent, learned, reference, repair_seed, end, attempt)
                elif isinstance(incumbent.base, GuardedCompletion):
                    release, attempt = repair_completion(world, incumbent, learned, reference, repair_seed, end, attempt)
                    if release is None:
                        incumbent = None
                if release is None and end - world.spent >= BUDGET.repair_fit + minimum:
                    release, attempt = fit_offer(world, learned, reference, repair_seed, end, BUDGET.repair_fit, attempt, incumbent)
                if release is not None:
                    monitor = monitor_for(world, release[0], repair_seed, monitor_arm, None)
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
        if not learned["cycles"]:
            key = save(learned, reference)
            learned["cycles"].append(dict(start=0, finish=world.spent, policy=key, selected="retreat", bank={"retreat": key},
                                          screen={}, proof=empty_proof("unverified_envelope"), goals=0, states=0,
                                          retained=0, forecast=None, fit_interactions=world.spent))
    while world.spent < TOTAL:
        episode(world, TOTAL, reference)
    if calibrator is not None:
        learned["probe_calibration"] = calibrator.calibration_cost
    return dict(learned, spent=world.spent, blocked=environment.blocked, initial_monitor_ready=first.get("ready"))
