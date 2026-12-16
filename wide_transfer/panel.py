"""Registered external simulator adapters and evaluator-only reference policies."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cache
from math import cos
from random import Random

import numpy as np

from online_study.worlds import Interface, Outcome
from wide_transfer.encoding import category, mesh, numeric


@dataclass(frozen=True)
class Family:
    simulator: str
    horizon: int
    baseline: float
    exact: bool = False


FAMILIES = {
    "mountain_car": Family("MountainCarContinuous-v0", 200, 0.25),
    "acrobot": Family("Acrobot-v1", 240, 0.25),
    "memory": Family("MiniGrid-MemoryS13Random-v0", 80, 0.25),
    "kuhn": Family("kuhn_poker", 3, 0.50, exact=True),
}
REGIMES = ("stationary", "dynamics", "objective", "observation", "actions")
FALLBACK = 127
RETREAT = category(("exit",))


def shifted(regime, switch, spent):
    return regime != "stationary" and spent >= switch


@cache
def observation_revision(token):
    return category(("revised sensor", token))


def revise(token, regime, active):
    return observation_revision(token) if regime == "observation" and active else token


def native_index(index, count, regime, active):
    return (index + 1) % count if regime == "actions" and active else index


@cache
def kuhn_game():
    import pyspiel

    return pyspiel.load_game("kuhn_poker")


@cache
def kuhn_initials():
    root = kuhn_game().new_initial_state()
    result = []
    for first, p0 in root.chance_outcomes():
        intermediate = root.child(first)
        for second, p1 in intermediate.chance_outcomes():
            result.append((p0 * p1, intermediate.child(second)))
    return tuple(result)


def kuhn_info(state, regime, active):
    if regime == "observation" and active:
        return observation_revision(category(state.history()[2:]))
    return category(state.information_state_string(0))


def kuhn_terminal(state, regime, active):
    payoff = state.returns()[0]
    return ((-payoff if regime == "objective" and active else payoff) + 2.0) / 4.0


def kuhn_bet(regime, active):
    return 0.2 if regime == "dynamics" and active else 0.5


def kuhn_after(state, action, regime, active):
    successor = state.child(native_index(action, 2, regime, active))
    if successor.is_terminal() or successor.current_player() == 0:
        return ((1.0, successor),)
    bet = kuhn_bet(regime, active)
    return ((1 - bet, successor.child(0)), (bet, successor.child(1)))


class GymTask:
    def __init__(self, family, spec, rng):
        import gymnasium as gym

        self.family, self.rng = family, rng
        if family == "memory":
            import minigrid  # Registers independently maintained task IDs with Gymnasium.

            self.env = gym.make(spec.simulator, max_episode_steps=spec.horizon, max_steps=spec.horizon)
        else:
            self.env = gym.make(spec.simulator, max_episode_steps=spec.horizon)
        self.base = self.env.unwrapped
        space = self.env.action_space
        self.actions = mesh(space.low, space.high) if isinstance(space, gym.spaces.Box) else tuple(range(space.n))
        self.space = self.env.observation_space
        self.success = None
        if family == "acrobot":
            self.height = 1.0
            self.base._terminal = lambda: -cos(self.base.state[0]) - cos(sum(self.base.state[:2])) > self.height

    def reset(self, regime, active):
        readout, _ = self.env.reset(seed=self.rng.getrandbits(32))
        if self.family == "memory":
            self.success = self.base.success_pos, self.base.failure_pos
        return self.encode(readout, regime, active)

    def encode(self, readout, regime, active):
        altered = regime == "observation" and active
        if self.family == "memory":
            image = readout["image"][1:-1, 2:] if altered else readout["image"]
            token = category((image.tolist(), None if altered else int(readout["direction"]), readout["mission"]))
        else:
            if altered:
                readout = np.array(readout, copy=True)
                readout[1 if self.family == "mountain_car" else 4:] = 0
            token = numeric(readout, self.space.low, self.space.high)
        return revise(token, regime, active)

    def step(self, action, regime, active):
        dynamics = regime == "dynamics" and active
        objective = regime == "objective" and active
        if self.family == "mountain_car":
            self.base.power = 0.0015 * (0.65 if dynamics else 1.0)
            self.base.goal_position = 0.55 if objective else 0.45
        elif self.family == "acrobot":
            self.base.LINK_MASS_2 = 1.5 if dynamics else 1.0
            self.base.torque_noise_max = 0.25 if dynamics else 0.0
            self.height = 1.3 if objective else 1.0
        else:
            self.base.success_pos, self.base.failure_pos = self.success[::-1] if objective else self.success
            if dynamics and self.rng.random() < 0.25:
                action = self.rng.choice(tuple(item for item in (0, 1, 2) if item != action))
        readout, reward, terminated, truncated, _ = self.env.step(self.actions[action])
        success = terminated and (self.family != "memory" or reward > 0)
        return self.encode(readout, regime, active), float(success), terminated or truncated

    def close(self):
        self.env.close()


class KuhnTask:
    actions = (0, 1)

    def __init__(self, rng):
        self.rng = rng
        self.state = None

    def reset(self, regime, active):
        self.state = self.rng.choice(kuhn_initials())[1]
        return kuhn_info(self.state, regime, active)

    def step(self, action, regime, active):
        branches = kuhn_after(self.state, action, "dynamics" if regime == "dynamics" else "stationary", active)
        self.state = branches[0][1] if len(branches) == 1 or self.rng.random() < branches[0][0] else branches[1][1]
        done = self.state.is_terminal()
        reward = float(self.rng.random() < kuhn_terminal(self.state, regime, active)) if done else 0.0
        return kuhn_info(self.state, regime, active), reward, done

    def close(self):
        pass


class ExternalEpisodes:
    """Charge resets and actions, preserve the native state at a hidden change."""

    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.rng = Random(seed)
        self.task = KuhnTask(self.rng) if spec.exact else GymTask(family, spec, self.rng)
        tokens = (*range(len(self.task.actions)), FALLBACK)
        self.interface = Interface(spec.horizon, FALLBACK, tokens, tokens)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = None
        self.mixed_start = None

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
            self.blocked += 1
            action = FALLBACK
        if action == FALLBACK:
            outcome = Outcome(RETREAT, self.baseline, 0, True)
        else:
            native = native_index(action, len(self.task.actions), self.regime, active)
            obs, reward, done = self.task.step(native, self.regime, active)
            outcome = Outcome(obs, reward, 0, done)
        if outcome.done:
            self.truncate()
        return action, outcome

    def truncate(self):
        self.start = None

    def close(self):
        self.task.close()


@cache
def kuhn_oracle(regime):
    active = regime != "stationary"

    def best(states):
        total = sum(mass for mass, _ in states)
        values = [total * FAMILIES["kuhn"].baseline]
        for action in (0, 1):
            future = defaultdict(list)
            direct = 0.0
            for mass, state in states:
                for probability, successor in kuhn_after(state, action, regime, active):
                    weight = mass * probability
                    if successor.is_terminal():
                        direct += weight * kuhn_terminal(successor, regime, active)
                    else:
                        future[kuhn_info(successor, regime, active)].append((weight, successor))
            values.append(direct + sum(best(group) for group in future.values()))
        return max(values)

    infosets = defaultdict(list)
    for mass, state in kuhn_initials():
        infosets[kuhn_info(state, regime, active)].append((mass, state))
    return sum(best(group) for group in infosets.values())


def kuhn_value(controller, regime, switch=0, conditional=False):
    """Integrate hidden cards, stochastic opponent moves, and terminal reward."""
    spec = FAMILIES["kuhn"]

    def terminal(weight, reward, step):
        return (weight, weight * reward) if not conditional or step >= switch else (0.0, 0.0)

    def continuation(state, context, alarm, step, mass):
        active = shifted(regime, switch, step)
        action = controller.action(context, spec.horizon - step + 1, alarm)
        if action == FALLBACK:
            return terminal(mass, spec.baseline, step)
        visits, value = 0.0, 0.0
        for probability, successor in kuhn_after(state, action, regime, active):
            weight = mass * probability
            if successor.is_terminal():
                count, gain = terminal(weight, kuhn_terminal(successor, regime, active), step)
            else:
                obs = kuhn_info(successor, regime, active)
                failed = alarm or controller.contradiction(context, action, Outcome(obs, 0.0, 0, False))
                following = controller.representation.advance(context, action, obs)
                count, gain = continuation(successor, following, failed, step + 1, weight)
            visits += count
            value += gain
        return visits, value

    values = [continuation(state, controller.representation.start(kuhn_info(state, regime,
                           shifted(regime, switch, 0))), False, 1, mass) for mass, state in kuhn_initials()]
    count = sum(value[0] for value in values)
    return sum(value[1] for value in values) / count if count else None


def memory_step(base):
    """Privileged shortest-path planning in the native grid and orientation."""
    origin = (*map(int, base.agent_pos), int(base.agent_dir))
    queue = deque([(origin, ())])
    visited = {origin}
    while queue:
        (x, y, direction), path = queue.popleft()
        if (x, y) == base.success_pos:
            return path[0] if path else 2
        if (x, y) == base.failure_pos:
            continue
        dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[direction]
        front = base.grid.get(x + dx, y + dy)
        options = [(0, (x, y, (direction - 1) % 4)), (1, (x, y, (direction + 1) % 4))]
        if front is None or front.can_overlap():
            options.append((2, (x + dx, y + dy, direction)))
        for action, state in options:
            if state not in visited:
                visited.add(state)
                queue.append((state, (*path, action)))
    return FALLBACK


def witness(env, family):
    """One feasible privileged reference. Excluded from the frozen learner."""
    task = env.task
    if family == "mountain_car":
        force = -1.0 if task.base.state[1] <= 0 else 1.0
        return next(i for i, action in enumerate(task.actions) if float(action[0]) == force)
    if family == "memory":
        if env.regime == "objective":
            task.base.success_pos, task.base.failure_pos = task.success[::-1]
        return memory_step(task.base)
    raise ValueError(f"no registered witness for {family}")
