"""Discover, compose, certify, monitor, and repair through one environment interface."""

from dataclasses import dataclass
from math import log
from typing import Protocol

from online_external_frontier import Explorer
from online_external_policy import plan as compose
from online_split_audit import log_evidence, lower_mean
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import ALPHA, Controller, LearningState, PlanningModel, Representation, signature
from online_study.worlds import Interface, Outcome


class Episodes(Protocol):
    interface: Interface
    spent: int
    blocked: int

    def reset(self) -> int: ...
    def step(self, action: int) -> tuple[int, Outcome]: ...
    def truncate(self) -> None: ...


Trace = list[tuple[int, int, Outcome]]


@dataclass(frozen=True)
class Schedule:
    initial: int = 4096
    fit: int = 2048
    screen: int = 768
    repair_fit: int = 1024
    repair_screen: int = 512
    repair_total: int = 3328
    renew: int = 1280
    lease: int = 1024
    reference_trials: int = 64


SCHEDULE = Schedule()


@dataclass(frozen=True)
class Trial:
    start: int
    observation: int
    trace: Trace
    returned: float
    alarm: tuple[int, bool] | None


def episode(environment: Episodes, limit: int, controller: Controller | None = None,
            explore: Explorer | None = None) -> Trial:
    start = environment.spent
    observation = state = environment.reset()
    context = controller.representation.start(state) if controller else ()
    trace = []
    alarm = None
    for remaining in range(environment.interface.horizon, 0, -1):
        if environment.spent >= limit:
            break
        if explore is not None:
            action = explore.action(state)
        else:
            action = controller.action(context, remaining, alarm is not None)
        executed, outcome = environment.step(action)
        trace.append((remaining, executed, outcome))
        if explore is not None:
            observed = outcome._replace(done=outcome.done and remaining > 1)
            explore.learn(state, executed, observed)
        else:
            expected = controller.guards.get((context, executed))
            if alarm is None and expected is not None and expected != signature(outcome):
                reward_only = (expected[0], expected[2]) == (outcome.observation, outcome.cost)
                alarm = environment.spent, reward_only
            context = controller.representation.advance(context, executed, outcome.observation)
        state = outcome.observation
        if outcome.done:
            break
    environment.truncate()
    returned = sum(outcome.reward for _, _, outcome in trace)
    if not 0 <= returned <= 1 + 1e-12:
        raise ValueError("episode returns must lie in [0, 1]")
    return Trial(start, observation, trace, min(returned, 1.0), alarm)


def motion(trial: Trial, goals: dict | None = None) -> Trace:
    trace = []
    for remaining, action, result in trial.trace:
        reward = goals.get(result.observation, 0.0) if goals else 0.0
        terminal = reward > 0 or (result.done and result.reward == 0)
        trace.append((remaining, action, result._replace(reward=reward, done=terminal)))
        if terminal:
            break
    return trace


def learn(environment, seed, limit, reference, retained):
    learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
    learner.learner.fallback_returns.extend(reference)
    explorer = Explorer(learner.active_actions, seed, reward_guided=True)
    for trial in retained:
        trace = motion(trial)
        state = trial.observation
        for remaining, action, result in trace:
            explorer.learn(state, action, result._replace(done=result.done and remaining > 1))
            state = result.observation
        learner.learner.learn(trial.observation, trace)
    trials = []
    while environment.spent < limit:
        trial = episode(environment, limit, explore=explorer)
        learner.learner.learn(trial.observation, trial.trace)
        trials.append(trial)
    if retained:
        signatures = {}
        for trial in trials:
            for _, _, outcome in trial.trace:
                signatures.setdefault(outcome.observation, set()).add((outcome.reward, outcome.done))
        goals = {obs: next(iter(seen))[0] for obs, seen in signatures.items()
                 if len(seen) == 1 and all(reward > 0 and done for reward, done in seen)}
        if goals:
            learner.learner = LearningState(environment.interface, UNINFORMATIVE)
            learner.learner.fallback_returns.extend(reference)
            for trial in retained:
                learner.learner.learn(trial.observation, motion(trial, goals))
            for trial in trials:
                learner.learner.learn(trial.observation, trial.trace)
    return learner, trials


def bank(learner):
    nominal, predicted = learner.propose()
    compact = PlanningModel(learner.learner.models[0], learner.learner)
    candidates = {"history": nominal}
    for penalty in (0.25, 1.0, 2.0):
        policy = compose(compact, penalty)
        policy.guards = {(ctx, action): result for (ctx, action), result in compact.guards.items()
                         if action in policy.table[ctx]}
        candidates[f"support_{penalty:g}"] = policy
    return candidates, predicted


def select(environment, candidates, limit):
    scores = {name: [] for name in candidates}
    while environment.spent + environment.interface.horizon + 1 <= limit:
        name = min(scores, key=lambda proposed: len(scores[proposed]))
        scores[name].append(episode(environment, limit, candidates[name]).returned)
    selected = max(scores, key=lambda name: sum(scores[name]) / len(scores[name]) if scores[name] else -1)
    return selected, scores


def audit(environment, candidate, reference, limit, reference_trials, attempt):
    """Independent reset trials after the candidate and its guards are fixed."""
    tail = ALPHA / (2 * attempt * (attempt + 1))
    references = []
    cap = environment.interface.horizon + 1
    for _ in range(reference_trials):
        if environment.spent + 2 + cap > limit:
            break
        references.append(episode(environment, limit, reference).returned)
    upper = 1 - lower_mean([1 - value for value in references], tail) if references else 1.0
    returns = []
    bound = 0.0
    alarm = None
    while upper < 1 and environment.spent + cap <= limit:
        trial = episode(environment, limit, candidate)
        returns.append(trial.returned)
        if trial.alarm is not None:
            alarm = trial.alarm
            break
        if log_evidence(returns, upper) > -log(tail):
            bound = lower_mean(returns, tail, upper) - upper
            if bound > 0:
                break
    return dict(bound=bound, upper=upper, returns=returns, reference=references, alarm=alarm)


def run(environment: Episodes, seed: str, budget: int, schedule: Schedule = SCHEDULE) -> dict:
    """Run without reading simulator internals or evaluator shift times."""
    horizon = environment.interface.horizon
    reference = Controller(Representation(), environment.interface.fallback)
    records, cycles, tickets, alarms = {}, [], [], []
    retained = []
    latest = []
    active = None
    attempt = 0
    initial = None

    def save(controller):
        record = controller.record()
        key = identifier(record)
        records.setdefault(key, record)
        return key

    def complete_fit(limit, screen_budget, fit_budget, cycle_seed, reference_return):
        nonlocal latest
        cap = min(environment.spent + fit_budget, limit)
        learner, latest = learn(environment, cycle_seed, cap, [reference_return], retained)
        candidates, predicted = bank(learner)
        screen_end = min(environment.spent + screen_budget, limit)
        name, scores = select(environment, candidates, screen_end)
        return candidates[name], dict(bank={name: save(controller) for name, controller in candidates.items()},
                                      selected=name, screen=scores, forecast=predicted["gain"],
                                      goals=sum(sum(outcome.reward > 0 for _, _, outcome in trial.trace) for trial in latest),
                                      states=len({trial.observation for trial in latest}
                                                 | {outcome.observation for trial in latest for _, _, outcome in trial.trace}),
                                      retained=len(retained))

    while environment.spent < budget:
        if budget - environment.spent < horizon + 3:
            episode(environment, budget, reference)
            continue
        start = environment.spent
        attempt += 1
        renewing = active is not None
        if renewing:
            limit = min(budget, start + schedule.renew)
            candidate = active
            entry = dict(renewal=True, selected_policy=save(candidate))
        else:
            limit = min(budget, schedule.initial if attempt == 1 else start + schedule.repair_total)
            reference_trial = episode(environment, limit, reference)
            candidate, entry = complete_fit(limit, schedule.screen if attempt == 1 else schedule.repair_screen,
                                            schedule.fit if attempt == 1 else schedule.repair_fit, f"{seed}:{attempt}",
                                            reference_trial.returned)
        proof = audit(environment, candidate, reference, limit, schedule.reference_trials, attempt)
        key = save(candidate)
        entry.update(start=start, finish=environment.spent, policy=key, proof=proof)
        cycles.append(entry)
        active = candidate if proof["bound"] > 0 else None
        alarm = proof["alarm"]
        if alarm is not None:
            alarms.append(dict(time=alarm[0], reward_only=alarm[1], stage="audit"))
            retained = latest if alarm[1] else []
        elif active is None:
            retained = []
        if attempt == 1:
            while environment.spent < min(budget, schedule.initial):
                episode(environment, min(budget, schedule.initial), reference)
            initial = key if active else None
        if active is None:
            continue

        start = environment.spent
        expiry = min(budget, start + schedule.lease)
        verified_floor = max(proof["upper"], sum(proof["returns"]) / len(proof["returns"]) - 0.15)
        returns = []
        while environment.spent + horizon + 1 <= expiry:
            trial = episode(environment, expiry, active)
            returns.append(trial.returned)
            if trial.alarm is not None:
                alarms.append(dict(time=trial.alarm[0], reward_only=trial.alarm[1], stage="guard"))
                retained = latest if trial.alarm[1] else []
                active = None
                break
            if log_evidence([1 - value for value in returns], 1 - verified_floor) > -log(0.01):
                alarms.append(dict(time=environment.spent, reward_only=False, stage="return"))
                retained = []
                active = None
                break
        tickets.append(dict(policy=key, start=start, end=environment.spent, returns=returns))
        if start == environment.spent:
            episode(environment, budget, reference)
            active = None

    return dict(initial=initial, records=records, cycles=cycles, tickets=tickets, alarms=alarms,
                spent=environment.spent, blocked=environment.blocked)
