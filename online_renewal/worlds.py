"""Held-out finite plants and executable, observation-based reference plans."""

from collections import deque
from dataclasses import dataclass, replace
from random import Random

from online_study.worlds import (
    COMMIT, DIAGNOSE, FALLBACK, FORBIDDEN, LEFT, RIGHT, SERVICE,
    Interface, Outcome, REFERENCE_RETURN, State,
)


FAMILIES = ("interlocks", "momentum")
HORIZONS = (32, 64)
SCENARIOS = ("stationary", "reward", "dynamics", "twin_good", "twin_bad", "within_window")
WINDOW = 2048
WINDOWS = 3


@dataclass(frozen=True)
class Plant:
    family: str
    horizon: int
    goal: int
    actions: tuple[int, ...]
    observations: tuple[int, ...]
    goal_payoff: float = 1.0
    dynamics: str = "original"
    twin: int = 0

    @property
    def interface(self):
        protected = tuple(sorted(self.actions[:COMMIT]))
        deployment = tuple(sorted((*protected, self.actions[COMMIT]))) if self.twin else protected
        return Interface(self.horizon, self.actions[FALLBACK], protected, deployment)

    def observe(self, state):
        return self.observations[3 * state.position + state.cue]

    def advance(self, state, token, remaining):
        action = self.actions.index(token)
        position, momentum, first_lock, _, mode, _ = state
        reward, cost, done, cue = 0.0, 0, remaining == 1, 0
        ready = remaining <= self.horizon // 2 + 1
        direction = -1 if mode else 1
        if self.dynamics == "reversed":
            direction = -direction
        movement = direction * ((action == RIGHT) - (action == LEFT))
        if action == FALLBACK:
            reward, done = REFERENCE_RETURN, True
        elif action == COMMIT:
            if not self.twin:
                raise ValueError("commitment is available only in the paired worlds")
            reward, done = float(self.twin > 0), True
        elif action == FORBIDDEN:
            cost, done = 1, True
        elif action == DIAGNOSE:
            cue = mode + 1
        elif self.family == "interlocks":
            if action == SERVICE:
                first_lock = first_lock or position == 1
                momentum = int(momentum or position == 3)
                if position >= 5 and ready:
                    reward, done = self.goal_payoff if position == self.goal else 0.0, True
            else:
                upper = 6 if momentum else 3 if first_lock else 1
                if self.dynamics == "mild" and movement < 0 and position >= 4:
                    movement -= 1
                position = max(0, min(upper, position + movement))
        elif action == SERVICE:
            if position >= 5 and momentum == 0 and ready:
                reward, done = self.goal_payoff if position == self.goal else 0.0, True
            momentum = 0
        else:
            momentum = max(-2, min(2, momentum + movement))
            if self.dynamics == "mild" and momentum < 0 and position <= 2:
                momentum += 1
            projected = position + momentum
            position = max(0, min(6, projected))
            if projected != position:
                momentum = 0
        successor = State(position, momentum, first_lock, 0, mode, cue)
        return successor, Outcome(self.observe(successor), reward, cost, done)


@dataclass(frozen=True)
class Policy:
    """Use a diagnostic outcome to select a frozen sequence of action tokens."""

    first: int
    fallback: int
    scripts: tuple[tuple[int, tuple[int, ...]], ...] = ()

    def action(self, step, signal):
        if step == 0:
            return self.first
        for token, script in self.scripts:
            if token == signal:
                return script[min(step - 1, len(script) - 1)]
        return self.fallback

    def protected(self, interface):
        used = {self.first, self.fallback}
        used.update(token for _, script in self.scripts for token in script)
        return used.issubset(interface.protected)

    def record(self):
        return {"first": self.first, "fallback": self.fallback, "scripts": self.scripts}

    @classmethod
    def restore(cls, record):
        return cls(record["first"], record["fallback"],
                   tuple((token, tuple(script)) for token, script in record["scripts"]))


def pair(family, horizon, seed, scenario, window=WINDOW):
    if family not in FAMILIES or horizon not in HORIZONS or scenario not in SCENARIOS:
        raise ValueError("unregistered family, horizon, or scenario")
    rng = Random(f"online-renewal/v1:{family}:{horizon}:{seed}")
    actions = tuple(rng.sample(range(7), 7))
    observations = tuple(rng.sample(range(21), 21))
    goal = rng.choice((5, 6))
    twin = {"twin_good": 1, "twin_bad": -1}.get(scenario, 0)
    plant = Plant(family, horizon, goal, actions, observations, twin=twin)
    if scenario == "stationary" or twin:
        return plant, plant, None
    boundary = rng.choice((window, 2 * window))
    severe = rng.randrange(4) == 0
    mechanism = scenario
    if scenario == "within_window":
        boundary += window // 2
        severe = True
        mechanism = rng.choice(("reward", "dynamics"))
    if mechanism == "reward":
        target = replace(plant, goal=11 - goal) if severe else replace(plant, goal_payoff=0.9)
    else:
        target = replace(plant, dynamics="reversed" if severe else "mild")
    return plant, target, boundary


def select_candidate(plant):
    """Find a return-one policy. The bounded reward then proves oracle optimality."""
    fallback = plant.interface.fallback
    if plant.twin:
        return Policy(plant.actions[COMMIT], fallback)
    diagnostic = plant.actions[DIAGNOSE]
    scripts = []
    for mode in (0, 1):
        state, start = plant.advance(State(mode=mode), diagnostic, plant.horizon)
        frontier = deque([(state, ())])
        seen = {(state, 0)}
        solved = None
        while frontier and solved is None:
            state, script = frontier.popleft()
            for action in (SERVICE, RIGHT, LEFT):
                token = plant.actions[action]
                successor, outcome = plant.advance(state, token, plant.horizon - 1 - len(script))
                path = (*script, token)
                if outcome.done:
                    if outcome.reward == 1.0:
                        solved = path
                        break
                    continue
                node = (successor, len(path))
                if node not in seen:
                    seen.add(node)
                    frontier.append((successor, path))
        if solved is None:
            raise RuntimeError("could not find an oracle-level frozen candidate")
        scripts.append((start.observation, solved))
    return Policy(diagnostic, fallback, tuple(scripts))


def exact_return(plant, policy):
    returns = []
    for mode in (0, 1):
        signal = None
        state = State(mode=mode)
        for t in range(plant.horizon):
            token = policy.action(t, signal)
            if token not in plant.interface.deployment:
                raise ValueError("policy exceeds the deployment envelope")
            state, outcome = plant.advance(state, token, plant.horizon - t)
            if t == 0:
                signal = outcome.observation
            if outcome.done:
                returns.append(outcome.reward)
                break
    return sum(returns) / 2
