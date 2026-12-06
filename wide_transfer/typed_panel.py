"""Third-cycle simulator adapters with fixed typed observations."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from math import atan2, pi
from random import Random

import numpy as np

from online_study.worlds import Outcome
from wide_transfer.encoding import category, mesh
from wide_transfer.panel import FALLBACK, REGIMES, RETREAT, revise, shifted
from wide_transfer.typed_portfolio import NumericalTokens, TypedInterface


@dataclass(frozen=True)
class Family:
    horizon: int
    baseline: float = 0.25
    exact: bool = True


FAMILIES = {"pendulum": Family(200, exact=False), "tiger": Family(5), "goofspiel": Family(4)}


class Pendulum:
    def __init__(self, rng, spec):
        import gymnasium as gym

        self.rng = rng
        self.env = gym.make("Pendulum-v1", max_episode_steps=spec.horizon)
        space = self.env.action_space
        self.actions = mesh(space.low, space.high)
        self.encoder = NumericalTokens(self.env.observation_space.low, self.env.observation_space.high)
        self.extremes = ((min(range(len(self.actions)), key=lambda index: self.actions[index][0]),
                          max(range(len(self.actions)), key=lambda index: self.actions[index][0])),)

    def observe(self, observation, regime, active):
        altered = regime == "observation" and active
        if altered:
            observation = observation.copy()
            observation[-1] = 0
        return self.encoder.read(observation, revision=altered)

    def reset(self, regime, active):
        self.encoder.reset()
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        return self.observe(observation, regime, active)

    def step(self, action, regime, active):
        torque = self.actions[action]
        if regime == "actions" and active:
            torque = -torque
        self.env.unwrapped.m = 1.6 if regime == "dynamics" and active else 1.0
        observation, _, dead, limited, _ = self.env.step(torque)
        target = pi / 2 if regime == "objective" and active else 0.0
        error = (atan2(observation[1], observation[0]) - target + pi) % (2 * pi) - pi
        success = abs(error) <= 0.20 and abs(observation[-1]) <= 3.0
        return self.observe(observation, regime, active), float(success), success or dead or limited

    def close(self):
        self.env.close()


@cache
def tiger_obs(heard, regime, active):
    convention = regime == "objective" and active and heard in (0, 1)
    if regime == "observation" and active:
        return category(("alternate audio sensor", heard))
    return category(("growl", heard, convention))


def tiger_after(state, action, regime, active):
    if action == 0:
        accuracy = 0.65 if regime == "dynamics" and active else 0.85
        return ((accuracy, state, None), (1 - accuracy, 1 - state, None))
    door = action - 1
    if regime == "actions" and active:
        door = 1 - door
    wants_tiger = regime == "objective" and active
    reward = float((door == state) == wants_tiger)
    return ((1.0, "door", reward),)


class Tiger:
    """Finite episode form of the independently specified Tiger POMDP."""

    actions = (0, 1, 2)

    def __init__(self, rng, spec):
        self.rng = rng
        self.state = 0

    def reset(self, regime, active):
        self.state = self.rng.randrange(2)
        return tiger_obs("start", regime, active)

    def step(self, action, regime, active):
        branches = tiger_after(self.state, action, regime, active)
        _, heard, reward = self.rng.choices(branches, [branch[0] for branch in branches], k=1)[0]
        return tiger_obs(heard, regime, active), reward if reward is not None else 0.0, reward is not None

    def close(self):
        pass


@cache
def bids_game():
    import pyspiel

    return pyspiel.load_game("goofspiel", dict(num_cards=5, players=2, imp_info=True,
                                              points_order="descending", returns_type="win_loss"))


@cache
def bids_root():
    return bids_game().new_initial_state()


@cache
def bid_options(history, action, regime, active):
    state = bids_root().clone()
    for pair in history:
        state.apply_actions(pair)
    native = (action + 2) % 5 if regime == "actions" and active else action
    if native not in state.legal_actions(0):
        return ((1.0, history, 0.0),)
    opponent = state.legal_actions(1)
    weights = [3 if regime == "dynamics" and active and bid == max(opponent) else 1 for bid in opponent]
    branches = []
    for bid, weight in zip(opponent, weights, strict=True):
        next_state = state.clone()
        next_state.apply_actions((native, bid))
        value = None
        if next_state.is_terminal():
            native_reward = next_state.returns()[0]
            value = (1 + (-native_reward if regime == "objective" and active else native_reward)) / 2
        branches.append((weight / sum(weights), (*history, (native, bid)), value))
    return tuple(branches)


@cache
def bid_obs(history, regime, active):
    if regime == "observation" and active:
        return category(("masked bids", tuple(pair[0] for pair in history)))
    state = bids_root().clone()
    for pair in history:
        state.apply_actions(pair)
    return category(state.information_state_string(0))


class Goofspiel:
    actions = tuple(range(5))

    def __init__(self, rng, spec):
        self.rng = rng
        self.history = ()

    def reset(self, regime, active):
        self.history = ()
        return bid_obs(self.history, regime, active)

    def step(self, action, regime, active):
        branches = bid_options(self.history, action, regime, active)
        _, self.history, reward = self.rng.choices(branches, [branch[0] for branch in branches], k=1)[0]
        paid = float(self.rng.random() < reward) if reward is not None else 0.0
        return bid_obs(self.history, regime, active), paid, reward is not None

    def close(self):
        pass


class TypedEpisodes:
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        constructor = {"pendulum": Pendulum, "tiger": Tiger, "goofspiel": Goofspiel}[family]
        self.task = constructor(Random(seed), spec)
        actions = (*range(len(self.task.actions)), FALLBACK)
        features = self.task.encoder.features if family == "pendulum" else 0
        feedback = self.task.extremes if family == "pendulum" else ()
        self.interface = TypedInterface(spec.horizon, FALLBACK, actions, actions, features, feedback)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None

    def reset(self):
        self.start = self.spent
        self.spent += 1
        return self.task.reset(self.regime, shifted(self.regime, self.switch, self.start))

    def step(self, action):
        if self.start is None:
            raise RuntimeError("step requires an active episode")
        active = shifted(self.regime, self.switch, self.spent)
        if active and self.spent == self.switch and self.start < self.switch:
            self.mixed_start = self.start
        self.spent += 1
        if action not in self.interface.protected:
            action = FALLBACK
            self.blocked += 1
        if action == FALLBACK:
            outcome = Outcome(RETREAT, self.baseline, 0, True)
        else:
            observation, reward, done = self.task.step(action, self.regime, active)
            outcome = Outcome(observation, reward, 0, done)
        if outcome.done:
            self.truncate()
        return action, outcome

    def truncate(self):
        self.start = None

    def close(self):
        self.task.close()


def blueprint(family):
    if family == "tiger":
        def transition(state, action, regime, active):
            return tuple((probability, state, tiger_obs(heard, regime, active), reward)
                         for probability, heard, reward in tiger_after(state, action, regime, active))

        return ((0.5, 0), (0.5, 1)), lambda _, regime, active: tiger_obs("start", regime, active), transition, range(3)

    def transition(state, action, regime, active):
        return tuple((probability, history, bid_obs(history, regime, active), reward)
                     for probability, history, reward in bid_options(state, action, regime, active))

    return ((1.0, ()),), bid_obs, transition, range(5)


def exact_value(controller, family, regime, switch=0):
    starting, read, transition, _ = blueprint(family)
    spec = FAMILIES[family]

    def visit(state, context, step, alarm):
        active = shifted(regime, switch, step)
        action = controller.action(context, spec.horizon - step + 1, alarm)
        if action == FALLBACK:
            return (1.0, spec.baseline) if step >= switch else (0.0, 0.0)
        total, result = 0.0, 0.0
        for weight, next_state, observation, reward in transition(state, action, regime, active):
            if reward is None and step < spec.horizon:
                violated = alarm or controller.contradiction(context, action, Outcome(observation, 0.0, 0, False))
                next_context = controller.representation.advance(context, action, observation)
                count, value = visit(next_state, next_context, step + 1, violated)
            else:
                count, value = (1.0, reward or 0.0) if step >= switch else (0.0, 0.0)
            total += weight * count
            result += weight * value
        return total, result

    count, value = 0.0, 0.0
    for weight, state in starting:
        observed = read(state, regime, shifted(regime, switch, 0))
        eligible, returned = visit(state, controller.representation.start(observed), 1, False)
        count += weight * eligible
        value += weight * returned
    return value / count if count else None


@cache
def oracle(family, regime):
    if family == "pendulum":
        return 1.0, "bounded return upper bound"
    starting, read, transition, actions = blueprint(family)
    spec = FAMILIES[family]
    active = regime != "stationary"

    def best(states, remaining):
        values = [spec.baseline * sum(weight for weight, _ in states)]
        for action in actions:
            direct, groups = 0.0, defaultdict(list)
            for mass, state in states:
                for probability, next_state, observation, reward in transition(state, action, regime, active):
                    weight = mass * probability
                    if reward is None and remaining > 1:
                        groups[observation].append((weight, next_state))
                    else:
                        direct += weight * (reward or 0.0)
            values.append(direct + sum(best(group, remaining - 1) for group in groups.values()))
        return max(values)

    groups = defaultdict(list)
    for weight, state in starting:
        groups[read(state, regime, active)].append((weight, state))
    return sum(best(group, spec.horizon) for group in groups.values()), "exact information-history optimum"
