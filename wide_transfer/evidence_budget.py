"""Use the interaction budget to seek a gain before auditing a frozen proposal."""

from dataclasses import dataclass
from math import log

from online_split_audit import log_evidence, lower_mean
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import ALPHA, Controller, Representation
from wide_transfer.core import episode, motion, select
from wide_transfer.develop import aligned_bank
from wide_transfer.portfolio import PortfolioExplorer


@dataclass(frozen=True)
class Budget:
    initial: int = 16384
    fit: int = 8192
    increment: int = 1024
    screen: int = 2048
    repair_fit: int = 2048
    repair_total: int = 8192
    renew: int = 2048
    lease: int = 1024
    reference_trials: int = 64


BUDGET = Budget()


class Fit:
    def __init__(self, environment, seed, reference, retained=()):
        self.learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
        self.learner.learner.fallback_returns.append(reference)
        self.explorer = PortfolioExplorer(self.learner.active_actions, seed, environment.interface.horizon)
        self.trials = []
        for trial in retained:
            self.add(trial.observation, motion(trial), update_explorer=True)

    def add(self, observation, trace, update_explorer):
        self.learner.learner.learn(observation, trace)
        if update_explorer:
            for remaining, action, result in trace:
                self.explorer.learn(observation, action, result._replace(done=result.done and remaining > 1))
                observation = result.observation

    def extend(self, environment, limit):
        while environment.spent < limit:
            self.explorer.begin()
            if self.explorer.successes.total():
                self.explorer.multiscale = False
            trial = episode(environment, limit, explore=self.explorer)
            self.add(trial.observation, trial.trace, update_explorer=False)
            productive = trial.trace and trial.trace[-1][2].done and trial.returned > self.learner.learner.reference
            self.explorer.finish(bool(productive))
            self.trials.append(trial)

    def proposes_action(self, candidates, horizon):
        return any(policy.action(policy.representation.start(obs), horizon) != policy.fallback
                   for policy in candidates.values() for obs in self.learner.learner.starts)

    def evidence(self, since):
        return dict(goals=sum(trial.returned > self.learner.learner.reference for trial in self.trials[since:]),
                    states=len(self.explorer.states), observed_episodes=len(self.trials))


def audit(environment, candidate, reference, limit, count, attempt):
    """Keep the original acceptance boundary and stop collecting futile trials."""
    tail = ALPHA / (2 * attempt * (attempt + 1))
    threshold = -log(tail)
    cap = environment.interface.horizon + 1
    references = []
    for _ in range(count):
        if environment.spent + 2 + cap > limit:
            break
        references.append(episode(environment, limit, reference).returned)
    upper = 1 - lower_mean([1 - value for value in references], tail) if references else 1.0
    values, missing, alarm, bound = [], [], None, 0.0
    reason = "budget"
    while upper < 1 and environment.spent + cap <= limit:
        trial = episode(environment, limit, candidate)
        values.append(trial.returned)
        missing.append(float(candidate.representation.start(trial.observation) not in candidate.table))
        if trial.alarm is not None:
            alarm, reason = trial.alarm, "guard"
            break
        if log_evidence(values, upper) > threshold:
            bound = lower_mean(values, tail, upper) - upper
            if bound > 0:
                reason = "gain"
                break
        if upper > 0 and log_evidence([1 - value for value in values], 1 - upper) > -log(0.01):
            reason = "futility"
            break
    return dict(bound=bound, upper=upper, returns=values, reference=references, alarm=alarm,
                reason=reason, missing=missing)


def run(environment, seed, budget, schedule=BUDGET):
    """Carry unused evidence forward and spend independent episodes on proposals with gain."""
    horizon = environment.interface.horizon
    fallback = environment.interface.fallback
    reference = Controller(Representation(), fallback)
    records, cycles, tickets, alarms = {}, [], [], []
    current_fit = previous = active = None
    retained = ()
    cycle_number = attempt = 0
    initial = None

    def save(policy):
        record = policy.record()
        key = identifier(record)
        records.setdefault(key, record)
        return key

    def proposed():
        candidates = aligned_bank(current_fit.learner)
        if previous is not None:
            del candidates["support_2"]
            candidates["previous"] = previous
        return candidates

    while environment.spent < budget:
        if budget - environment.spent < horizon + 3:
            episode(environment, budget, reference)
            continue
        start = environment.spent
        cycle_number += 1
        first = cycle_number == 1
        candidate = None
        if active:
            limit = min(budget, start + schedule.renew)
            candidate = active
            entry = dict(renewal=True, selected_policy=save(candidate))
        else:
            limit = min(budget, schedule.initial if first else start + schedule.repair_total)
            if current_fit is None:
                observed = episode(environment, limit, reference).returned
                current_fit = Fit(environment, f"{seed}:{cycle_number}", observed, retained)
            samples = len(current_fit.trials)
            fit_allowance = schedule.fit if first else schedule.repair_fit
            # Keep enough room for several complete candidate episodes, even for long tasks.
            reserve = min((limit - start) // 2, max(384, 6 * (horizon + 1) + 2 * schedule.reference_trials))
            cap = max(environment.spent, limit - reserve)
            current_fit.extend(environment, min(cap, environment.spent + fit_allowance))
            bank = proposed()
            while not current_fit.proposes_action(bank, horizon) and environment.spent < cap:
                current_fit.extend(environment, min(cap, environment.spent + schedule.increment))
                bank = proposed()
            planned = current_fit.proposes_action(bank, horizon)
            entry = dict(bank={name: save(policy) for name, policy in bank.items()},
                         retained=len(retained), fit_interactions=environment.spent - start,
                         forecast=None, **current_fit.evidence(samples))
            if planned:
                # Preserve most of the reserved time for independently sampled confirmation.
                screen_end = min(limit, environment.spent + min(schedule.screen, max(horizon + 1, reserve // 3)))
                name, scores = select(environment, bank, screen_end)
                candidate = bank[name]
                entry.update(selected=name, screen=scores)
            else:
                entry.update(selected="history", screen={})
                current_fit.extend(environment, limit)

        if candidate is None:
            proof = dict(bound=0.0, upper=1.0, returns=[], reference=[], alarm=None,
                         reason="no_candidate", missing=[])
        else:
            attempt += 1
            proof = audit(environment, candidate, reference, limit, schedule.reference_trials, attempt)
        key = save(candidate or reference)
        entry.update(start=start, finish=environment.spent, policy=key, proof=proof)
        cycles.append(entry)
        active = candidate if proof["bound"] > 0 else None
        if proof["alarm"]:
            time, reward_only = proof["alarm"]
            alarms.append(dict(time=time, reward_only=reward_only, stage="audit"))
            retained = tuple(current_fit.trials) if reward_only and current_fit else ()
            current_fit = None
        if first:
            while environment.spent < min(budget, schedule.initial):
                episode(environment, min(budget, schedule.initial), reference)
            initial = key if active else None
        if not active:
            continue

        previous = active
        start = environment.spent
        expiry = min(budget, start + schedule.lease)
        floor = max(proof["upper"], sum(proof["returns"]) / len(proof["returns"]) - 0.15)
        unseen_upper = 1 - lower_mean([1 - value for value in proof["missing"]], 0.01)
        returns, missing = [], []
        while environment.spent + horizon + 1 <= expiry:
            trial = episode(environment, expiry, active)
            returns.append(trial.returned)
            missing.append(float(active.representation.start(trial.observation) not in active.table))
            alarm = trial.alarm
            if alarm is not None:
                alarms.append(dict(time=alarm[0], reward_only=alarm[1], stage="guard"))
                retained = tuple(current_fit.trials) if alarm[1] and current_fit else ()
            elif log_evidence([1 - value for value in returns], 1 - floor) > -log(0.01):
                alarms.append(dict(time=environment.spent, reward_only=False, stage="return"))
                retained = ()
                alarm = environment.spent, False
            elif log_evidence(missing, unseen_upper) > -log(0.01):
                alarms.append(dict(time=environment.spent, reward_only=False, stage="support"))
                retained = ()
                alarm = environment.spent, False
            if alarm is not None:
                current_fit = active = None
                break
        tickets.append(dict(policy=key, start=start, end=environment.spent, returns=returns))
        if environment.spent == start:
            episode(environment, budget, reference)
            active = None

    return dict(initial=initial, records=records, cycles=cycles, tickets=tickets, alarms=alarms,
                spent=environment.spent, blocked=environment.blocked)
