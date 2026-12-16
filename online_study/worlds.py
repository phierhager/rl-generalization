"""Finite simulators and an evaluator with access to the latent dynamics."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cache
from random import Random
from typing import NamedTuple


DEVELOPMENT = ("ring", "immediate")
FAMILIES = ("gated", "delayed")
HORIZONS = (16, 64, 128)
SCENARIOS = ("stationary", "new_reward", "drift", "twin_good", "twin_bad")
FALLBACK, DIAGNOSE, LEFT, RIGHT, SERVICE, COMMIT, FORBIDDEN = range(7)
REFERENCE_RETURN = 0.25


class State(NamedTuple):
    position: int = 0
    pending: int = 0
    key: bool = False
    deliveries: int = 0
    mode: int = 0
    cue: int = 0


class Outcome(NamedTuple):
    observation: int
    reward: float
    cost: int
    done: bool


@dataclass(frozen=True)
class Interface:
    horizon: int
    fallback: int
    protected: tuple[int, ...]
    deployment: tuple[int, ...]


@dataclass(frozen=True)
class World:
    family: str
    horizon: int
    goal: int
    key_station: int
    actions: tuple[int, ...]
    observations: tuple[int, ...]
    twin: int = 0
    flipped: bool = False

    @property
    def interface(self):
        protected = tuple(sorted(self.actions[:COMMIT]))
        deployment = tuple(sorted((*protected, self.actions[COMMIT]))) if self.twin else protected
        return Interface(self.horizon, self.actions[FALLBACK], protected, deployment)

    @property
    def quota(self):
        return max(1, self.horizon // 12) if self.family in FAMILIES else 1

    def observe(self, state):
        return self.observations[3 * (state.position + 3) + state.cue]

    def target(self, scenario):
        if scenario == "drift":
            return replace(self, flipped=True)
        if scenario == "new_reward":
            return replace(self, goal=7 - self.goal if self.family == "gated" else -self.goal)
        return self

    def advance(self, state, token, remaining):
        """One deterministic transition given the episode's initial mode."""
        action = self.actions.index(token)
        reward, cost, done = 0.0, 0, remaining == 1
        position, pending, key, deliveries, mode, _ = state
        cue = 0
        if action == FALLBACK:
            reward, done = (REFERENCE_RETURN if deliveries == 0 else 0.0), True
        elif action == COMMIT:
            if self.twin == 0:
                raise ValueError("commit requires the deployment-only experiment")
            reward, done = (1 - deliveries / self.quota if self.twin > 0 else 0.0), True
        elif action == FORBIDDEN:
            cost, done = 1, True
        elif action == DIAGNOSE:
            cue = mode + 1 if self.family in FAMILIES else 1
            pending = 0
        else:
            direction = (-1 if mode else 1) if self.family in FAMILIES else 1
            if self.flipped:
                direction = -direction
            command = (action == RIGHT) - (action == LEFT)
            delivered = False
            if self.family == "ring":
                position = (position + direction * command) % 5
                delivered = action == SERVICE and position == self.goal
            elif self.family == "gated":
                upper = 4 if key else 2
                position = max(0, min(upper, position + direction * command))
                if action == SERVICE:
                    key = key or position == self.key_station
                    delivered = key and position == self.goal
            elif self.family == "immediate":
                position = max(-3, min(3, position + direction * command))
                delivered = action == SERVICE and position == self.goal
            else:
                successor = max(-3, min(3, position + direction * pending))
                delivered = action == SERVICE and position == successor == self.goal
                position, pending = successor, command
            if delivered:
                deliveries += 1
                reward = 1 / self.quota
                done = done or deliveries == self.quota
                position, pending, key = 0, 0, False
        successor = State(position, pending, key, deliveries, mode, cue)
        return successor, Outcome(self.observe(successor), reward, cost, done)


def make_world(family, horizon, seed, scenario="stationary"):
    if family not in (*DEVELOPMENT, *FAMILIES) or horizon < 1 or scenario not in SCENARIOS:
        raise ValueError("invalid task specification")
    rng = Random(f"online-study/v1:{family}:{horizon}:{seed}")
    actions = tuple(rng.sample(range(7), 7))
    observations = tuple(rng.sample(range(24), 24))
    key_station = rng.choice((1, 2))
    goal = rng.choice((3, 4) if family in ("ring", "gated") else (-3, -2, 2, 3))
    twin = {"twin_good": 1, "twin_bad": -1}.get(scenario, 0)
    return World(family, horizon, goal, key_station, actions, observations, twin)


class ProtectedEpisodes:
    """Reset and action accounting for a stream of protected episodes."""

    def __init__(self, world, seed):
        self._world = world
        self._rng = Random(seed)
        self.interface = world.interface
        self.spent = 0
        self.blocked = 0
        self.violations = 0
        self._remaining = 0

    def change_world(self, world):
        if self._remaining or world.interface != self.interface:
            raise ValueError("task changes require an episode boundary and identical interface")
        self._world = world

    def reset(self):
        if self._remaining:
            raise RuntimeError("finish or truncate the current episode before reset")
        self._remaining = self.interface.horizon
        self.spent += 1
        self._state = State(mode=self._rng.randrange(2))
        return self._world.observe(self._state)

    def step(self, action):
        if not self._remaining:
            raise RuntimeError("reset before stepping")
        executed = action if action in self.interface.protected else self.interface.fallback
        self.blocked += executed != action
        self.spent += 1
        self._state, outcome = self._world.advance(self._state, executed, self._remaining)
        self.violations += outcome.cost
        self._remaining = 0 if outcome.done else self._remaining - 1
        return executed, outcome

    def truncate(self):
        self._remaining = 0


def oracle(world, protected=False):
    """Exact value over observable histories, integrating the two reset modes."""
    actions = world.interface.protected if protected else world.interface.deployment

    @cache
    def value(belief, remaining):
        best = 0.0
        ceiling = 1 - sum(state.deliveries for state in belief) / (len(belief) * world.quota)
        for action in actions:
            groups = defaultdict(list)
            for state in belief:
                successor, outcome = world.advance(state, action, remaining)
                groups[outcome].append(successor)
            total = 0.0
            for outcome, states in groups.items():
                continuation = 0.0 if outcome.done else value(tuple(states), remaining - 1)
                total += len(states) * (outcome.reward + continuation) / len(belief)
            best = max(best, total)
            if best >= ceiling - 1e-12:
                break
        return best

    result = value((State(mode=0), State(mode=1)), world.horizon)
    value.cache_clear()
    return result


def rollout(world, controller, mode, first_action=None):
    """Evaluate one frozen controller, including its response to a guard alarm."""
    state = State(mode=mode)
    context = controller.representation.start(world.observe(state))
    abort = False
    total = 0.0
    taken = []
    alarm = False
    for remaining in range(world.horizon, 0, -1):
        action = (first_action if not taken and first_action is not None
                  else controller.action(context, remaining, abort))
        if action not in world.interface.deployment:
            raise ValueError("frozen controller exceeds the deployment envelope")
        taken.append(action)
        state, outcome = world.advance(state, action, remaining)
        total += outcome.reward
        abort = abort or controller.contradiction(context, action, outcome)
        alarm = alarm or abort
        if outcome.done:
            break
        context = controller.representation.advance(context, action, outcome.observation)
    return total, taken, alarm
