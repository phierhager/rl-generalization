"""Use pathwise fallback guarantees to renew positive gain without deployment gaps."""

from dataclasses import dataclass
from math import log

from online_split_audit import log_evidence, lower_mean
from online_study.experiment import identifier
from online_study.learning import ALPHA, Controller, Representation
from wide_transfer.core import episode, select
from wide_transfer.evidence_budget import BUDGET, audit
from wide_transfer.typed_learner import refill
from wide_transfer.typed_portfolio import TypedInterface, restore as restore_typed


@dataclass(frozen=True)
class EnvelopeInterface(TypedInterface):
    fixed_retreat: float | None = None
    early_exit_floor: float | None = None
    terminal_rewards_only: bool = False

    @property
    def can_preserve_retreat(self):
        return (self.terminal_rewards_only and self.fixed_retreat is not None and self.early_exit_floor is not None
                and self.early_exit_floor >= self.fixed_retreat)


class DeadlineController:
    def __init__(self, base):
        self.base = base
        self.representation = base.representation
        self.fallback = base.fallback
        self.guards = base.guards
        self.table = base.table

    def action(self, context, remaining, abort=False):
        return self.fallback if remaining == 1 else self.base.action(context, remaining, abort)

    def contradiction(self, context, action, result):
        return self.base.contradiction(context, action, result)

    def record(self):
        return dict(deadline=self.base.record(), rows=[], fallback=self.fallback)


def restore(record, horizon):
    if "deadline" in record:
        return DeadlineController(restore_typed(record["deadline"], horizon))
    return restore_typed(record, horizon)


def violates_contract(trials, interface):
    for trial in trials:
        for remaining, action, result in trial.trace:
            if not result.done and result.reward != 0:
                return True
            if action == interface.fallback and result.reward != interface.fixed_retreat:
                return True
            if remaining > 1 and action != interface.fallback and result.done and trial.returned < interface.early_exit_floor:
                return True
    return False


def refresh(returns, proof, attempt):
    """Test new episode returns against the independently measured retreat bound."""
    if not returns:
        return None
    tail = ALPHA / (2 * attempt * (attempt + 1))
    upper = proof["upper"]
    if log_evidence(returns, upper) <= -log(tail):
        return None
    bound = lower_mean(returns, tail, upper) - upper
    return dict(proof, bound=bound, returns=returns, reason="rolling") if bound > 0 else None


def seek(environment, model, prior, end, schedule, first, contract_ok):
    horizon = environment.interface.horizon
    start = environment.spent
    size = len(model.trials)
    desired = schedule.fit if first else schedule.repair_fit
    remaining = end - start
    reserve = min(remaining // 2, max(384, 6 * (horizon + 1) + 2 * schedule.reference_trials))
    cap = max(start, end - reserve)
    model.advance(environment, min(cap, start + desired), effort=desired if first else desired // 2)

    def candidates():
        options = model.bank()
        if prior is not None:
            del options["partial_pool"]
            options["previous"] = prior.base
        bank = {name: DeadlineController(policy) for name, policy in options.items()}
        usable = any(policy.action(policy.representation.start(obs), horizon) != policy.fallback
                     for policy in bank.values() for obs in model.state.starts)
        return bank, usable

    bank, usable = candidates()
    while not usable and environment.spent < cap:
        next_fit = min(cap, environment.spent + schedule.increment)
        model.advance(environment, next_fit, effort=schedule.increment // 2)
        bank, usable = candidates()
    evidence = dict(goals=sum(trial.returned > model.state.reference for trial in model.trials[size:]),
                    states=len(model.explore.compact.states), forecast=None, fit_interactions=environment.spent - start)
    if contract_ok and violates_contract(model.trials[size:], environment.interface):
        contract_ok = False
    if not contract_ok or not usable:
        model.advance(environment, end, effort=0)
        return bank, None, {}, evidence, contract_ok
    screening = min(end, environment.spent + min(schedule.screen, max(horizon + 1, reserve // 3)))
    name, scores = select(environment, bank, screening)
    if any(value < environment.interface.fixed_retreat for values in scores.values() for value in values):
        return bank, None, scores, evidence, False
    return bank, name, scores, evidence, True


def lease(environment, policy, budget, schedule, proof):
    interface = environment.interface
    expiry = min(budget, environment.spent + schedule.lease)
    floor = max(proof["upper"], sum(proof["returns"]) / len(proof["returns"]) - 0.15)
    unseen_upper = 1 - lower_mean([1 - value for value in proof["missing"]], 0.01)
    returns, missing = [], []
    while environment.spent + interface.horizon + 1 <= expiry:
        trial = episode(environment, expiry, policy)
        returns.append(trial.returned)
        missing.append(float(policy.representation.start(trial.observation) not in policy.table))
        if violates_contract((trial,), interface) or trial.returned < interface.fixed_retreat:
            return returns, dict(time=environment.spent, reward_only=False, stage="envelope")
        if trial.alarm:
            return returns, dict(time=trial.alarm[0], reward_only=trial.alarm[1], stage="guard")
        for stage, values, evidence_limit in (("return", [1 - value for value in returns], 1 - floor),
                                               ("support", missing, unseen_upper)):
            if log_evidence(values, evidence_limit) > -log(0.01):
                return returns, dict(time=environment.spent, reward_only=False, stage=stage)
    return returns, None


def run(environment, seed, budget, schedule=BUDGET):
    """Restrict deployment to an independently checkable outcome envelope."""
    interface = environment.interface
    horizon = interface.horizon
    reference = Controller(Representation(), interface.fallback)
    approved = previous = proof = model = initial = None
    records, cycles, tickets, alarms = {}, [], [], []
    retained = ()
    contract_ok = interface.can_preserve_retreat
    attempt = 0

    def save(policy):
        data = policy.record()
        sha = identifier(data)
        records.setdefault(sha, data)
        return sha

    while environment.spent < budget:
        if budget - environment.spent < horizon + 3:
            episode(environment, budget, reference)
            continue
        if proof is not None:
            start = environment.spent
            returns, alarm = lease(environment, approved, budget, schedule, proof)
            tickets.append(dict(policy=save(approved), start=start, end=environment.spent, returns=returns))
            if alarm:
                alarms.append(alarm)
                if alarm["stage"] == "envelope":
                    contract_ok = False
                retained = tuple(model.trials) if alarm["reward_only"] and model else ()
                model = None
            if alarm is None and returns:
                attempt += 1
                proof = refresh(returns, proof, attempt)
            else:
                proof = None
            if proof is not None:
                cycles.append(dict(renewal=True, start=start, finish=environment.spent,
                                   policy=save(approved), proof=proof))
            if environment.spent == start and environment.spent < budget:
                episode(environment, budget, reference)
            continue

        start = environment.spent
        first = not cycles
        end = min(budget, schedule.initial if first else start + schedule.repair_total)
        if model is None:
            model = refill(environment, f"{seed}:{len(cycles)}", end, reference, retained)
        before = contract_ok
        compatible = contract_ok and model.state.reference == interface.fixed_retreat
        bank, name, scores, evidence, contract_ok = seek(environment, model, previous, end, schedule, first, compatible)
        if before and not contract_ok:
            alarms.append(dict(time=environment.spent, reward_only=False, stage="envelope"))
        candidate = bank[name] if name is not None else None
        attempt += candidate is not None
        checked = audit(environment, candidate, reference, end, schedule.reference_trials, attempt) if candidate else None
        if checked is None:
            checked = dict(bound=0.0, upper=1.0, returns=[], reference=[], alarm=None,
                           reason="no_candidate" if contract_ok else "unverified_envelope", missing=[])
        elif (any(value < interface.fixed_retreat for value in checked["returns"])
              or any(value != interface.fixed_retreat for value in checked["reference"])):
            contract_ok = False
            checked.update(bound=0.0, reason="unverified_envelope")
            alarms.append(dict(time=environment.spent, reward_only=False, stage="envelope"))
        key = save(candidate if candidate is not None else reference)
        cycles.append(dict(bank={name: save(policy) for name, policy in bank.items()}, start=start,
                           finish=environment.spent, policy=key, selected=name or "compact", screen=scores,
                           retained=len(retained), proof=checked, **evidence))
        if checked["alarm"]:
            time, reward_only = checked["alarm"]
            alarms.append(dict(time=time, reward_only=reward_only, stage="audit"))
            retained = tuple(model.trials) if reward_only else ()
            model = None
        if checked["bound"] > 0:
            previous = approved = candidate
            proof = checked
        if first:
            while environment.spent < min(budget, schedule.initial):
                episode(environment, min(budget, schedule.initial), reference)
            initial = key if proof is not None else None

    return dict(initial=initial, records=records, cycles=cycles, tickets=tickets, alarms=alarms,
                spent=environment.spent, blocked=environment.blocked)
