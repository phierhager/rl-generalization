"""The native two-body LQR with task payoffs based on finite-horizon cost."""

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


LQR_HORIZON = 81
LQR_GAIN, LQR_COST, LQR_EDITED_COST = .65, .10, .30
LQR_CONTROLS = np.arange(-8.0, 9.0)


def native_linear_response(physics):
    import mujoco

    model = physics.model.ptr
    width = model.nq + model.nv

    def response(state, command):
        data = mujoco.MjData(model)
        data.qpos[:] = state[:model.nq]
        data.qvel[:] = state[model.nq:]
        data.ctrl[:] = command
        mujoco.mj_step(model, data)
        return np.r_[data.qpos, data.qvel]

    a = np.column_stack([response(axis, 0.0) for axis in np.eye(width)])
    b = response(np.zeros(width), 1.0)
    return a, b


def quadratic_oracle(a, b, penalty, schedule):
    following = np.zeros_like(a)
    gains = []
    for scale, effort in reversed(schedule):
        control = scale * b
        cost = penalty + following
        factor = float(control @ cost @ control) + .5 * effort * scale**2
        cross = control @ cost @ a
        following = a.T @ cost @ a - np.outer(cross, cross) / factor
        gains.append((factor, cross))
    return following, tuple(reversed(gains))


class LqrTask:
    actions = tuple(range(len(LQR_CONTROLS)))

    def __init__(self, rng, spec):
        from dm_control import suite

        self.rng, self.floor, self.horizon = rng, spec.baseline, spec.horizon
        self.native = suite.load("lqr", "lqr_2_1", task_kwargs={"random": rng.getrandbits(32)})
        self.a, self.b = native_linear_response(self.native.physics)
        dimensions = self.native.physics.model.nq
        width = len(self.b)
        self.penalty = np.diag(np.r_[np.full(dimensions, .5), np.zeros(width - dimensions)])
        self.feedback = ((0, len(self.actions) - 1),)
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))

    def read(self, masked):
        state = self.native.physics.state().copy()
        if masked:
            state[self.native.physics.model.nq:] = 0
        return self.encoder.read(state, revision=masked)

    def reset(self, regime, active):
        self.native.task.random.seed(self.rng.getrandbits(32))
        self.native.reset()
        self.initial = self.native.physics.state().copy()
        self.retreat_state = self.initial.copy()
        self.uncontrolled, self.accumulated = 0.0, 0.0
        self.schedule = []
        self.encoder.reset()
        return self.read(regime == "observation" and active)

    def step(self, command, regime, active):
        gain = LQR_GAIN if regime == "dynamics" and active else 1.0
        effort = LQR_EDITED_COST if regime == "objective" and active else LQR_COST
        if regime == "actions" and active:
            command = (command + 3) % len(self.actions)
        control = LQR_CONTROLS[command] * gain
        transition = self.native.step(np.asarray([control]))
        state = self.native.physics.state()
        self.schedule.append((gain, effort))
        self.accumulated += float(state @ self.penalty @ state) + .5 * effort * control**2
        self.retreat_state = self.a @ self.retreat_state
        self.uncontrolled += float(self.retreat_state @ self.penalty @ self.retreat_state)
        done = transition.last() or len(self.schedule) >= self.horizon - 1
        payout = 0.0
        if done:
            optimum, _ = quadratic_oracle(self.a, self.b, self.penalty, self.schedule)
            denominator = self.uncontrolled - float(self.initial @ optimum @ self.initial)
            gain = np.clip((self.uncontrolled - self.accumulated) / denominator, 0, 1) if denominator > 1e-9 else 0.0
            payout = self.floor + (1 - self.floor) * gain
        return self.read(regime == "observation" and active), float(payout), bool(done)

    def close(self):
        self.native.close()


class LqrWitness:
    def __init__(self, task, mode):
        self.task, self.mode = task, mode
        scale = LQR_GAIN if mode == "dynamics" else 1.0
        effort = LQR_EDITED_COST if mode == "objective" else LQR_COST
        _, self.gains = quadratic_oracle(task.a, task.b, task.penalty, [(scale, effort)] * (task.horizon - 1))

    def action(self):
        t = len(self.task.schedule)
        factor, cross = self.gains[t]
        linear = cross @ self.task.native.physics.state()
        costs = factor * LQR_CONTROLS**2 + 2 * linear * LQR_CONTROLS
        chosen = int(np.argmin(costs))
        return (chosen - 3) % len(LQR_CONTROLS) if self.mode == "actions" else chosen
