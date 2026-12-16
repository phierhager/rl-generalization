"""Offer a scoped repair for an absolute, independently metered service lease."""

from dataclasses import asdict, dataclass
import json

from online_split_audit import lower_mean
from wide_transfer.absolute_lease_audit import Observation, ProtectedModes, certify, longest_feasible_lease
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.feedback_composition import restore_trial, trace_record
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.repeat_assurance_repair import controller as original_controller
from wide_transfer.scope_shift_monitor import audit_scope
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


LEASE, MAX_LEASE, ORDINARY_RESERVE = 'absolute_lease_retention', 380, 24


@dataclass(frozen=True)
class PressureCapability:
    catalogue: ProtectedModes
    allowed_commands: tuple[int, ...]
    substitute: int


class RestrictedController:
    def __init__(self, candidate, allowed, substitute):
        self.candidate, self.allowed, self.substitute = candidate, frozenset(allowed), substitute
        self.base, self.representation = candidate.base, candidate.representation
        self.fallback, self.guards, self.table = candidate.fallback, candidate.guards, candidate.table

    def action(self, state, remaining, abort=False):
        proposed = self.candidate.action(state, remaining, abort)
        if proposed in self.allowed or proposed == self.fallback:
            return proposed
        return self.substitute


def retained(ticket):
    return ticket is not None and ticket[0] == LEASE


def controller(reference, ticket, horizon):
    if retained(ticket):
        _, candidate, allowed, substitute, _ = ticket
        return RestrictedController(original_controller(reference, candidate, horizon), allowed, substitute)
    return original_controller(reference, ticket, horizon)


def retain(augmented, reference, candidate, seed, floor, score):
    """Read a capability from the protected interface and audit the complete offer."""
    native = augmented.environment
    start, horizon = augmented.spent, augmented.interface.horizon
    capability = native.pressure_capability()
    receipt = dict(start=start, finish=start, approved=False, status='no_protected_model', original=candidate)
    if capability is None:
        return None, None, None, receipt
    allowed = tuple(capability.allowed_commands)
    if (not allowed or not set(allowed) <= set(augmented.interface.protected)
            or capability.substitute not in allowed):
        raise ValueError('the independent pressure contract must supply a legal command restriction')
    plan = longest_feasible_lease(capability.catalogue, remaining=TOTAL - start, episode_cap=horizon + 1,
                                  max_lease=MAX_LEASE, ordinary_reserve=ORDINARY_RESERVE)
    receipt.update(capability=asdict(capability), plan=None if plan is None else asdict(plan), status='budget')
    if plan is None:
        return None, None, None, receipt
    ticket = (LEASE, candidate, allowed, capability.substitute, plan.service_episodes)
    policy = controller(reference, ticket, horizon)
    checked = CheckedTrials(augmented)
    journal, exits = [], []

    def observe(mode, phase, index):
        checkpoint = checked.spent
        native.select_pressure_mode(mode)
        try:
            trial = protected_trial(checked, policy, floor, checked.spent + horizon + 1)
            authentic = native.pressure_mode_verified(mode)
            raw = score(trial)
        finally:
            native.select_pressure_mode(capability.catalogue.ordinary)
        journal.append((mode, phase, index, trace_record(trial, raw), authentic))
        if phase == 'ordinary':
            exits.append(policy.base.withdrawal(trial) is not None)
        return Observation(raw, checked.spent - checkpoint, authentic)

    result = certify(capability.catalogue, observe, baseline=floor, episode_cap=horizon + 1,
                     remaining=plan.audit_allowance, lease=plan.service_episodes, seed=seed,
                     ordinary_reserve=ORDINARY_RESERVE)
    receipt.update(finish=checked.spent, status=result.status, approved=result.approved, trials=tuple(journal),
                   required=result.required_pressure_resets, pressure_samples=len(result.pressure),
                   ordinary_samples=len(result.ordinary), gain_lower=result.gain_lower)
    if not result.approved:
        return None, None, None, receipt
    observed = len(result.ordinary)
    withdrawn = sum(exits)
    scope = audit_scope(observed, withdrawn)
    anchor = lower_mean([trial.raw_payout for trial in result.ordinary], MONITOR_TAIL)
    return ticket, anchor, scope, receipt


def replay_retention(receipt, capability, reference, candidate, horizon, start, seed, floor):
    if receipt['start'] != start or json.dumps(receipt['original']) != json.dumps(candidate):
        raise ValueError('the lease tests must follow the same fitted and scoped candidate')
    if capability is None:
        if receipt['status'] != 'no_protected_model' or receipt['approved'] or receipt['finish'] != start:
            raise ValueError('an unverifiable model cannot authorize a retained lease')
        return None, None
    if json.dumps(receipt['capability'], sort_keys=True) != json.dumps(asdict(capability), sort_keys=True):
        raise ValueError('the recorded pressure contract differs from the verified interface')
    plan = longest_feasible_lease(capability.catalogue, remaining=TOTAL - start, episode_cap=horizon + 1,
                                  max_lease=MAX_LEASE, ordinary_reserve=ORDINARY_RESERVE)
    if receipt['plan'] != (None if plan is None else asdict(plan)):
        raise ValueError('the lease must reserve the registered audit and operations budget')
    if plan is None:
        if receipt['status'] != 'budget' or receipt['approved'] or receipt['finish'] != start:
            raise ValueError('a lease requires a complete audit and service allowance')
        return None, None
    ticket = LEASE, candidate, tuple(capability.allowed_commands), capability.substitute, plan.service_episodes
    policy = controller(reference, ticket, horizon)
    journal = iter(receipt['trials'])
    exits = []

    def observe(mode, phase, index):
        name, step, number, record, authentic = next(journal)
        trial = restore_trial(record)
        if ((name, step, number) != (mode, phase, index) or not trial.trace or not trial.trace[-1][-1].done
                or trial.returned < floor or not follows(policy, trial)):
            raise ValueError('the audit receipt changed its protected mode, outcome, or executed policy')
        if phase == 'ordinary':
            exits.append(policy.base.withdrawal(trial) is not None)
        return Observation(record[-1], len(trial.trace) + 1, authentic)

    result = certify(capability.catalogue, observe, baseline=floor, episode_cap=horizon + 1,
                     remaining=plan.audit_allowance, lease=plan.service_episodes, seed=seed,
                     ordinary_reserve=ORDINARY_RESERVE)
    disposition = (result.status, result.approved, result.required_pressure_resets,
                   len(result.pressure), len(result.ordinary), result.gain_lower, start + result.interactions)
    recorded = tuple(receipt[field] for field in ('status', 'approved', 'required', 'pressure_samples',
                                                  'ordinary_samples', 'gain_lower', 'finish'))
    if disposition != recorded or next(journal, None) is not None:
        raise ValueError('the signed evidence does not reproduce the metered lease decision')
    return (ticket, audit_scope(len(exits), sum(exits))) if result.approved else (None, None)
