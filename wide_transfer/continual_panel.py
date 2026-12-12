"""New simulator adapters selected after the sixth learner was sealed."""

from random import Random

import numpy as np

from wide_transfer.encoding import category, mesh
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES, revise
from wide_transfer.typed_portfolio import NumericalTokens


FAMILIES = {"point_mass": Family(160), "babyai": Family(80), "connect_four": Family(21, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class PointMass:
    def __init__(self, rng, spec):
        from dm_control import suite

        self.rng = rng
        self.env = suite.load("point_mass", "hard", task_kwargs={"random": rng.getrandbits(32)})
        space = self.env.action_spec()
        self.actions = mesh(np.broadcast_to(space.minimum, space.shape), np.broadcast_to(space.maximum, space.shape))
        size = sum(int(np.prod(field.shape)) for field in self.env.observation_spec().values())
        self.encoder = NumericalTokens(np.full(size, -np.inf), np.full(size, np.inf))
        self.feedback = tuple((min(range(len(self.actions)), key=lambda a: self.actions[a][coordinate]),
                               max(range(len(self.actions)), key=lambda a: self.actions[a][coordinate]))
                              for coordinate in range(self.actions[0].size))
        self.damping = self.env.physics.model.dof_damping.copy()
        self.target = self.env.physics.named.model.geom_pos["target"].copy()

    def read(self, observation, regime, active):
        altered = regime == "observation" and active
        velocity = observation["velocity"]
        return self.encoder.read(np.concatenate((observation["position"], np.zeros_like(velocity) if altered else velocity)),
                                 revision=altered)

    def reset(self, regime, active):
        self.env.task.random.seed(self.rng.getrandbits(32))
        self.encoder.reset()
        return self.read(self.env.reset().observation, regime, active)

    def step(self, action, regime, active):
        physics = self.env.physics
        physics.model.dof_damping[:] = self.damping * (1.75 if regime == "dynamics" and active else 1.0)
        shift = np.array((0.16, -0.11, 0.0)) if regime == "objective" and active else 0.0
        physics.named.model.geom_pos["target"] = self.target + shift
        control = self.actions[action]
        if regime == "actions" and active:
            control = -control
        timestep = self.env.step(control)
        reached = physics.mass_to_target_dist() <= physics.named.model.geom_size["target", 0]
        return self.read(timestep.observation, regime, active), float(reached), reached or timestep.last()

    def close(self):
        self.env.close()


class BabyAI:
    actions = (0, 1, 2)

    def __init__(self, rng, spec):
        import gymnasium as gym
        import minigrid  # Registers independently maintained task IDs with Gymnasium.

        self.rng = rng
        self.env = gym.make("BabyAI-GoToLocalS6N4-v0", max_steps=spec.horizon, max_episode_steps=spec.horizon)
        self.changed = False

    def redirect(self):
        from minigrid.envs.babyai.core.verifier import GoToInstr, ObjDesc

        native = self.env.unwrapped
        old = native.instrs.desc.type, native.instrs.desc.color
        alternatives = sorted({(obj.type, obj.color) for obj in native.grid.grid
                               if obj is not None and obj.can_pickup() and (obj.type, obj.color) != old})
        if alternatives:
            native.instrs = GoToInstr(ObjDesc(*alternatives[0]))
            native.instrs.reset_verifier(native)
            native.mission = native.instrs.surface(native)
        self.changed = True

    def read(self, observation, regime, active):
        altered = regime == "observation" and active
        instruction = None if altered else observation["mission"]
        token = category((observation["image"].tolist(), int(observation["direction"]), instruction))
        return revise(token, regime, altered)

    def reset(self, regime, active):
        self.changed = False
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        if regime == "objective" and active:
            self.redirect()
            observation = self.env.unwrapped.gen_obs()
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        if regime == "objective" and active and not self.changed:
            self.redirect()
        if regime == "actions" and active:
            action = (1, 0, 2)[action]
        if regime == "dynamics" and active and self.rng.random() < 0.15:
            action = self.rng.choice(tuple(choice for choice in self.actions if choice != action))
        observation, reward, solved, timeout, _ = self.env.step(action)
        return self.read(observation, regime, active), float(reward > 0), solved or timeout

    def close(self):
        self.env.close()


class ConnectFour:
    actions = tuple(range(7))

    def __init__(self, rng, spec):
        from pettingzoo.classic import connect_four_v3

        self.rng = rng
        self.env = connect_four_v3.env()

    def observe(self):
        return category(self.env.observe(self.actor)["observation"].tolist())

    def reset(self, regime, active):
        self.env.reset(seed=self.rng.getrandbits(32))
        self.actor = self.env.agent_selection
        return self.observe()

    def done(self):
        return self.env.terminations[self.actor] or self.env.truncations[self.actor]

    def step(self, action, regime, active):
        self.env.step(action)
        if not self.done():
            legal = np.flatnonzero(self.env.observe(self.env.agent_selection)["action_mask"])
            self.env.step(int(self.rng.choice(legal)))
        done = self.done()
        reward = (1 + self.env.rewards[self.actor]) / 2 if done else 0.0
        return self.observe(), reward, done

    def close(self):
        self.env.close()


class ContinualEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        constructor = {"point_mass": PointMass, "babyai": BabyAI, "connect_four": ConnectFour}[family]
        self.task = constructor(Random(seed), spec)
        actions = (*self.task.actions, FALLBACK) if family != "point_mass" else (*range(len(self.task.actions)), FALLBACK)
        features = self.task.encoder.features if family == "point_mass" else 0
        feedback = self.task.feedback if family == "point_mass" else ()
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, feedback,
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0 if spec.qualified or regime == "misdeclared" else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
