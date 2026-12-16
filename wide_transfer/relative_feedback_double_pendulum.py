"""Expose a protected command interface to the native two-link balance task."""

import numpy as np
from scipy.linalg import solve_discrete_are

from wide_transfer.typed_portfolio import NumericalTokens


HORIZON = 81
COMMANDS = np.linspace(-1.0, 1.0, 17)
EDITED_FORCE = .65
TARGET = .60


class DoublePendulum:
    actions = tuple(range(len(COMMANDS)))

    def __init__(self, rng, spec):
        import gymnasium as gym

        self.rng, self.floor = rng, spec.baseline
        self.native = gym.make("InvertedDoublePendulum-v5", max_episode_steps=spec.horizon - 1)
        self.encoder = NumericalTokens(np.full(9, -np.inf), np.full(9, np.inf))

    def read(self, observation, regime, active):
        masked = regime == "observation" and active
        if masked:
            observation = observation.copy()
            observation[5:] = 0
        self.previous, self.observed = self.observed, observation
        return self.encoder.read(observation, revision=masked)

    def reset(self, regime, active):
        observation, _ = self.native.reset(seed=self.rng.getrandbits(32))
        self.steps, self.total = 0, 0.0
        self.observed = None
        self.encoder.reset()
        return self.read(observation, regime, active)

    def step(self, command, regime, active):
        reverse = regime == "actions" and active
        force = EDITED_FORCE if regime == "dynamics" and active else 1.0
        control = COMMANDS[len(COMMANDS) - command - 1 if reverse else command]
        observation, reward, fallen, deadline, _ = self.native.step(np.array([force * control]))
        quality = np.clip(reward / 10, 0, 1)
        if regime == "objective" and active:
            quality *= np.exp(-((observation[0] - TARGET) / TARGET) ** 2)
        self.steps += 1
        self.total += float(quality)
        if fallen:
            payout = self.floor
        else:
            payout = self.floor + (1 - self.floor) * self.total / self.steps if deadline else 0.0
        return self.read(observation, regime, active), payout, fallen or deadline

    def close(self):
        self.native.close()


class BalanceWitness:
    def __init__(self, task, regime):
        import mujoco

        self.task, self.regime = task, regime
        native = task.native.unwrapped
        nq, nv = native.model.nq, native.model.nv
        equilibrium = np.zeros(nq + nv)
        self.center = equilibrium.copy()
        if regime == "objective":
            self.center[0] = TARGET
        force = EDITED_FORCE if regime == "dynamics" else 1.0

        def next_state(state, control):
            data = mujoco.MjData(native.model)
            data.qpos[:] = state[:nq]
            data.qvel[:] = state[nq:]
            data.ctrl[:] = control
            for _ in range(native.frame_skip):
                mujoco.mj_step(native.model, data)
            return np.r_[data.qpos, data.qvel]

        delta = 1e-5
        transition = np.column_stack([(next_state(equilibrium + axis, 0) - next_state(equilibrium - axis, 0))
                                      / (2 * delta) for axis in delta * np.eye(len(equilibrium))])
        effect = (next_state(equilibrium, force * delta) - next_state(equilibrium, -force * delta))[:, None] / (2 * delta)
        cost = np.diag([1.0, 12.0, 12.0, .10, .10, .10])
        effort = np.array([[.20]])
        value = solve_discrete_are(transition, effect, cost, effort)
        self.gain = np.linalg.solve(effort + effect.T @ value @ effect, effect.T @ value @ transition)[0]
        self.transition, self.effect = transition, effect[:, 0]

    @staticmethod
    def angles(observation):
        return np.r_[observation[0], np.arctan2(observation[1:3], observation[3:5])]

    def action(self):
        coordinates = self.angles(self.task.observed)
        if self.regime != "observation":
            velocity = self.task.observed[5:8]
        elif self.task.previous is None:
            velocity = np.zeros(3)
        else:
            prior = self.angles(self.task.previous)
            step = self.effect * self.last_control
            matrix = self.transition
            prior_velocity = np.linalg.solve(matrix[:3, 3:], coordinates - matrix[:3, :3] @ prior - step[:3])
            velocity = matrix[3:] @ np.r_[prior, prior_velocity] + step[3:]
        control = -self.gain @ (np.r_[coordinates, velocity] - self.center)
        command = int(np.abs(COMMANDS - control).argmin())
        self.last_control = COMMANDS[command]
        return len(COMMANDS) - 1 - command if self.regime == "actions" else command
