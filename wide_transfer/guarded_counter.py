"""Guard, serialize, and restore a learned stochastic commitment controller."""

from dataclasses import asdict, dataclass, replace
from random import Random

import numpy as np

from online_study.learning import Controller
from wide_transfer.core import episode
from wide_transfer.counter_structure_development import CounterFit, CounterPolicy, HiddenCounterFit, HiddenCounterPolicy, Structure
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.public_readout_development import PublicVector


@dataclass(frozen=True, eq=False)
class CounterPrediction:
    fitted: CounterFit | HiddenCounterFit
    current: tuple[int, int, int]
    action: int
    floor: float

    def __eq__(self, outcome):
        observation, payout, _ = outcome
        if not isinstance(observation, PublicVector):
            return False
        fields = raw(observation)
        fit, state = self.fitted, self.fitted.structure
        active = (state.banked, state.pending) if state.opponent is None else (state.banked, state.opponent, state.pending)
        visible = fields[list(active)]
        if not np.isfinite(visible).all() or np.any(visible < 0) or np.any(visible % 1 != 0):
            return False
        saved, rival, carry = state.state(fields)
        own, other, pending = self.current
        win = saved >= fit.target and (fit.max_opponent is None or rival <= fit.max_opponent)
        if (payout > self.floor) != win or rival < other:
            return False
        if self.action == state.bank:
            if saved != own + pending or carry != 0:
                return False
            if saved >= fit.target:
                return rival == other
        elif saved != own:
            return False
        elif carry > pending:
            return rival == other and any(carry - pending == amount for amount, _ in fit.increments)
        elif carry != 0:
            return False
        if isinstance(fit, HiddenCounterFit):
            return True
        return any(rival - other == amount for amount, _ in fit.transitions[other])

    def __getitem__(self, _key):
        return None


class GuardedCounter(Controller):
    def __init__(self, fit, floor, fallback):
        factory = HiddenCounterPolicy if isinstance(fit, HiddenCounterFit) else CounterPolicy
        self.continuation = factory(fit, fallback)
        super().__init__(self.continuation.representation, fallback)
        self.fit, self.floor = fit, floor

    def action(self, context, remaining, abort=False):
        self.guards.clear()
        action = self.continuation.action(context, remaining, abort)
        if action != self.fallback:
            state = self.fit.structure.state(raw(context[0]))
            self.guards[context, action] = CounterPrediction(self.fit, state, action, self.floor)
        return action

    def record(self):
        return dict(counter_feedback=asdict(self.fit), floor=self.floor, fallback=self.fallback, rows=[])

    @classmethod
    def restore(cls, record):
        values = dict(record["counter_feedback"])
        values["structure"] = Structure(**values["structure"])
        values["increments"] = tuple(map(tuple, values["increments"]))
        if "survival" in values:
            values["survival"] = tuple(values["survival"])
            fit = HiddenCounterFit(**values)
        else:
            values["transitions"] = tuple(tuple(map(tuple, probabilities)) for probabilities in values["transitions"])
            fit = CounterFit(**values)
        return DeadlineController(cls(fit, record["floor"], record["fallback"]))


def hidden_counter(fit, horizon):
    if fit.max_opponent < fit.target - 1:
        return None
    previous = np.zeros(fit.target)
    previous[0] = 1.
    rates = []
    for _ in range(horizon):
        following = np.zeros_like(previous)
        for other, mass in enumerate(previous):
            for increment, probability in fit.transitions[other]:
                if other + increment < fit.target:
                    following[other + increment] += mass * probability
        survival = float(following.sum())
        rates.append(min(1., survival))
        if not survival:
            break
        previous = following / survival
    return HiddenCounterFit(replace(fit.structure, opponent=None), fit.target, fit.increments, tuple(rates), fit.supported)


class Uniform:
    def __init__(self, actions, seed):
        self.actions, self.random = actions, Random(seed)

    def action(self, _observation):
        return self.random.choice(self.actions)

    def learn(self, _observation, _action, _outcome):
        pass


def compatible(fit, trials, floor, fallback):
    for trial in trials:
        before = trial.observation
        for _, action, result in trial.trace:
            after = result.observation
            if action != fallback and isinstance(before, PublicVector):
                state = fit.structure.state(raw(before))
                if min(state) < 0 or state[1] >= fit.target:
                    return False
                illegal = action == fit.structure.roll and state[0] + state[2] >= fit.target
                if illegal and result.done and result.reward == floor and isinstance(after, PublicVector):
                    if state != fit.structure.state(raw(after)):
                        return False
                elif CounterPrediction(fit, state, action, floor) != (after, result.reward, result.cost):
                    return False
            before = after
    return True


def recheck_counter(world, incumbent, seed, limit):
    interface = world.interface
    cap, floor = interface.horizon + 1, interface.fixed_retreat
    scout_end = min(limit - 8 * cap, world.spent + 256)
    if world.spent + 3 * cap > scout_end:
        return None, 0
    base = incumbent.base.fit
    actions = (base.structure.bank, base.structure.roll)
    probe, trials = Uniform(actions, seed), []
    while world.spent + cap <= scout_end:
        trials.append(episode(world, scout_end, explore=probe))
    resets = [raw(trial.observation) for trial in trials if isinstance(trial.observation, PublicVector)]
    if not resets:
        return None, 0
    opponent = base.structure.opponent
    if opponent is not None and all(values[opponent] < 0 for values in resets):
        base = hidden_counter(base, interface.horizon)
        if base is None:
            return None, len(trials)
    swapped = replace(base, structure=replace(base.structure, bank=actions[1], roll=actions[0]))
    candidates = [model for model in (base, swapped) if compatible(model, trials, floor, interface.fallback)]
    if len(candidates) != 1:
        return None, len(trials)
    policy = DeadlineController(GuardedCounter(candidates[0], floor, interface.fallback))
    for _ in range(8):
        trial = episode(world, limit, policy)
        if trial.alarm is not None:
            return None, len(trials)
    return policy, len(trials)
