"""Use the typed proposal portfolio with independent return audits and leases."""

from dataclasses import replace
from math import log

from online_split_audit import log_evidence, lower_mean
from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer.core import episode, motion, select
from wide_transfer.evidence_budget import BUDGET, audit
from wide_transfer.typed_portfolio import PortfolioFit


def refill(environment, seed, limit, reference, retained):
    observed = episode(environment, limit, reference).returned
    learner = PortfolioFit(environment.interface, seed, observed)
    for trial in retained:
        neutral = replace(trial, trace=motion(trial), returned=0.0, alarm=None)
        learner.explore.replay(neutral)
        learner.learn(neutral)
    return learner


def prepare(environment, model, previous, start, limit, first, schedule):
    horizon = environment.interface.horizon
    before = len(model.trials)
    fit_budget = schedule.fit if first else schedule.repair_fit
    reserve = min((limit - start) // 2, max(384, 6 * (horizon + 1) + 2 * schedule.reference_trials))
    cap = max(environment.spent, limit - reserve)
    fit_end = min(cap, environment.spent + fit_budget)
    model.advance(environment, fit_end, effort=fit_budget if first else fit_budget // 2)

    def proposals():
        bank = model.bank()
        if previous is not None:
            del bank["partial_pool"]
            bank["previous"] = previous
        valid = any(policy.action(policy.representation.start(obs), horizon) != policy.fallback
                    for policy in bank.values() for obs in model.state.starts)
        return bank, valid

    bank, valid = proposals()
    while not valid and environment.spent < cap:
        model.advance(environment, min(cap, environment.spent + schedule.increment), effort=schedule.increment // 2)
        bank, valid = proposals()
    evidence = dict(goals=sum(trial.returned > model.state.reference for trial in model.trials[before:]),
                    states=len(model.explore.compact.states), forecast=None,
                    fit_interactions=environment.spent - start)
    if not valid:
        model.advance(environment, limit, effort=0)
        return bank, None, {}, evidence
    screen_end = min(limit, environment.spent + min(schedule.screen, max(horizon + 1, reserve // 3)))
    name, scores = select(environment, bank, screen_end)
    return bank, name, scores, evidence


def deploy(environment, policy, budget, schedule, proof):
    expiry = min(budget, environment.spent + schedule.lease)
    cap = environment.interface.horizon + 1
    floor = max(proof["upper"], sum(proof["returns"]) / len(proof["returns"]) - 0.15)
    unseen_upper = 1 - lower_mean([1 - value for value in proof["missing"]], 0.01)
    returns, missing = [], []
    while environment.spent + cap <= expiry:
        trial = episode(environment, expiry, policy)
        returns.append(trial.returned)
        missing.append(float(policy.representation.start(trial.observation) not in policy.table))
        if trial.alarm:
            return returns, dict(time=trial.alarm[0], reward_only=trial.alarm[1], stage="guard")
        for stage, values, evidence_limit in (("return", [1 - value for value in returns], 1 - floor),
                                               ("support", missing, unseen_upper)):
            if log_evidence(values, evidence_limit) > -log(0.01):
                return returns, dict(time=environment.spent, reward_only=False, stage=stage)
    return returns, None


def run(environment, seed, budget, schedule=BUDGET):
    horizon = environment.interface.horizon
    reference = Controller(Representation(), environment.interface.fallback)
    previous = active = model = initial = None
    records, cycles, tickets, alarms = {}, [], [], []
    retained = ()
    attempt = 0

    def save(policy):
        record = policy.record()
        key = identifier(record)
        records.setdefault(key, record)
        return key

    while environment.spent < budget:
        if budget - environment.spent < horizon + 3:
            episode(environment, budget, reference)
            continue
        start = environment.spent
        first = not cycles
        if active is not None:
            candidate = active
            limit = min(budget, start + schedule.renew)
            record = {"renewal": True}
        else:
            limit = min(budget, schedule.initial if first else start + schedule.repair_total)
            if model is None:
                model = refill(environment, f"{seed}:{len(cycles)}", limit, reference, retained)
            bank, name, scores, evidence = prepare(environment, model, previous, start, limit, first, schedule)
            candidate = bank[name] if name is not None else None
            record = dict(bank={tag: save(policy) for tag, policy in bank.items()},
                          selected=name or "compact", screen=scores, retained=len(retained), **evidence)
        if candidate is None:
            proof = dict(bound=0.0, upper=1.0, returns=[], reference=[], alarm=None, reason="no_candidate", missing=[])
        else:
            attempt += 1
            proof = audit(environment, candidate, reference, limit, schedule.reference_trials, attempt)
        key = save(candidate if candidate is not None else reference)
        record.update(start=start, finish=environment.spent, policy=key, proof=proof)
        cycles.append(record)
        active = candidate if proof["bound"] > 0 else None
        if proof["alarm"]:
            time, reward_only = proof["alarm"]
            alarms.append(dict(time=time, reward_only=reward_only, stage="audit"))
            retained = tuple(model.trials) if reward_only and model else ()
            model = None
        if first:
            while environment.spent < min(budget, schedule.initial):
                episode(environment, min(budget, schedule.initial), reference)
            initial = key if active is not None else None
        if active is None:
            continue

        previous = active
        start = environment.spent
        returns, alarm = deploy(environment, active, budget, schedule, proof)
        tickets.append(dict(policy=key, start=start, end=environment.spent, returns=returns))
        if alarm:
            alarms.append(alarm)
            retained = tuple(model.trials) if alarm["reward_only"] and model else ()
            model = active = None
        if environment.spent == start and environment.spent < budget:
            episode(environment, budget, reference)
            active = None

    return dict(initial=initial, records=records, cycles=cycles, tickets=tickets, alarms=alarms,
                spent=environment.spent, blocked=environment.blocked)
