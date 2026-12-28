"""Native interception, contact manipulation, and multi-agent search tasks."""

from functools import cache
from random import Random

import numpy as np

from wide_transfer.encoding import category
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.typed_portfolio import NumericalTokens


RESCUE_TARGETS, RESCUE_AGENTS, RAYS = 6, 2, 12
RESCUE_DISCOUNT, RESCUE_JITTER = 0.80, 0.20
FAMILIES = {"space_invaders": Family(160), "insert_peg": Family(200), "search_and_rescue": Family(160),
            "invaders_unprotected": Family(160, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


def oracle_upper(family, _regime, _draw):
    floor = FAMILIES[family].baseline
    if family == "search_and_rescue":
        return floor + (1 - floor) * (1 - RESCUE_JITTER * (1 - RESCUE_DISCOUNT))
    return 1.0


class Invaders:
    def __init__(self, rng, spec):
        from minatar import Environment

        self.env = Environment("space_invaders", difficulty_ramping=False)
        self.rng, self.floor, self.protected = rng, spec.baseline, spec.qualified
        self.actions = tuple(self.env.minimal_action_set())
        self.cache = {}

    def read(self, masked):
        cells = self.env.state().astype(np.uint8)
        if masked:
            cells[:, :, 2:4] = 0
        key = np.packbits(cells).tobytes()
        if key not in self.cache:
            if len(self.cache) >= 8192:
                self.cache.clear()
            self.cache[key] = SpatialToken(category(key.hex()), cells)
        return self.cache[key]

    def reset(self, regime, active):
        self.env.seed(self.rng.getrandbits(32))
        self.env.last_action = self.actions[0]
        self.env.reset()
        self.env.env.pos = self.rng.randrange(10)
        self.env.env.alien_dir = self.rng.choice((-1, 1))
        self.completed = 0
        return self.read(regime == "observation" and active)

    def step(self, action, regime, active):
        if regime == "actions" and active:
            action = (3, 2, 1, 0)[action]
        self.env.sticky_action_prob = .25 if regime == "dynamics" and active else .10
        reward, lost = self.env.act(self.actions[action])
        self.completed += int(reward)
        goal = 8 if regime == "objective" and active else 6
        success = self.completed >= goal and not lost
        payout = 1.0 if success else self.floor if lost and self.protected else 0.0
        return self.read(regime == "observation" and active), payout, bool(success or lost)

    def close(self):
        pass


def axis_commands(shape, amplitudes):
    size = int(np.prod(shape))
    commands = (np.zeros(shape), *(value * axis.reshape(shape) for axis in np.eye(size) for value in amplitudes))
    feedback = tuple((1 + i * len(amplitudes), (i + 1) * len(amplitudes)) for i in range(size))
    return commands, feedback


class InsertPeg:
    def __init__(self, rng, spec):
        from dm_control import suite

        self.rng, self.floor = rng, spec.baseline
        self.env = suite.load("manipulator", "insert_peg", task_kwargs={"random": rng.getrandbits(32)})
        self.actions, self.feedback = axis_commands(self.env.action_spec().shape, (-1.0, -0.5, 0.5, 1.0))
        self.gear = self.env.physics.model.actuator_gear.copy()
        width = sum(int(np.prod(field.shape)) for field in self.env.observation_spec().values())
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))

    def read(self, observation, masked):
        fields = [np.zeros_like(values).ravel() if masked and key in ("object_vel", "arm_vel") else np.ravel(values)
                  for key, values in observation.items()]
        return self.encoder.read(np.concatenate(fields), revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        self.inserted = self.grasped = 0
        self.env.task.random.seed(self.rng.getrandbits(32))
        self.env.physics.model.actuator_gear[:] = self.gear
        return self.read(self.env.reset().observation, regime == "observation" and active)

    def step(self, action, regime, active):
        command = self.actions[action]
        if regime == "actions" and active:
            command = -np.roll(command, 1)
        physics = self.env.physics
        physics.model.actuator_gear[:] = (.65 if regime == "dynamics" and active else 1.0) * self.gear
        timestep = self.env.step(command)
        tip = physics.site_distance("peg_tip", "target_peg_tip")
        center = physics.site_distance("peg", "target_peg")
        grasp = physics.site_distance("peg_grasp", "grasp")
        pinch = physics.site_distance("peg_pinch", "pinch")
        self.inserted = self.inserted + 1 if max(tip, center) <= .01 else 0
        self.grasped = self.grasped + 1 if max(grasp, pinch) <= .012 else 0
        success = self.grasped >= 16 if regime == "objective" and active else self.inserted >= 8
        done = bool(timestep.last())
        payout = 1.0 if success else self.floor if done else 0.0
        return self.read(timestep.observation, regime == "observation" and active), payout, bool(success or done)

    def close(self):
        self.env.close()


@cache
def rescue_kernel(horizon):
    import jax
    from jumanji.environments.swarms.search_and_rescue.dynamics import RandomWalk
    from jumanji.environments.swarms.search_and_rescue.env import SearchAndRescue
    from jumanji.environments.swarms.search_and_rescue.generator import RandomGenerator
    from jumanji.environments.swarms.search_and_rescue.observations import AgentAndTargetObservationFn

    generator = RandomGenerator(num_searchers=RESCUE_AGENTS, num_targets=RESCUE_TARGETS)
    view = AgentAndTargetObservationFn(RAYS, .4, .1, .4, .02, generator.env_size)
    base = SearchAndRescue(time_limit=horizon, generator=generator, observation=view)
    changed = SearchAndRescue(time_limit=horizon, generator=generator, observation=view,
                              target_dynamics=RandomWalk(acc_std=.00025, vel_max=.0035))
    return jax.jit(base.reset), jax.jit(base.step), jax.jit(changed.step), jax.random.PRNGKey


class Rescue:
    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.payoffs = Random(rng.getrandbits(64))
        self.restart, self.interact, self.stronger_walk, self.key = rescue_kernel(spec.horizon)
        self.actions, self.feedback = axis_commands((RESCUE_AGENTS, 2), (-1.0, 1.0))
        for coordinate in np.eye(2):
            self.actions += tuple(np.broadcast_to(value * coordinate, (RESCUE_AGENTS, 2)).copy() for value in (-1.0, 1.0))
        width = RESCUE_AGENTS * (3 * RAYS + 2) + 1
        self.encoder = NumericalTokens(-np.ones(width), np.ones(width))

    def read(self, observation, masked):
        rays, positions = np.asarray(observation.searcher_views), np.asarray(observation.positions)
        if masked:
            rays, positions = rays.copy(), np.zeros_like(positions)
            rays[..., 1::2] = -1
        values = np.r_[rays.ravel(), positions.ravel(), observation.targets_remaining]
        return self.encoder.read(values, revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        self.credited = np.zeros(RESCUE_AGENTS, dtype=bool)
        self.state, timestep = self.restart(self.key(np.uint32(self.rng.getrandbits(32))))
        return self.read(timestep.observation, regime == "observation" and active)

    def step(self, action, regime, active):
        command = self.actions[action]
        if regime == "actions" and active:
            command = command[::-1].copy()
            command[:, 0] *= -1
        transition = self.stronger_walk if regime == "dynamics" and active else self.interact
        self.state, timestep = transition(self.state, np.asarray(command, dtype=np.float32))
        self.credited |= np.asarray(timestep.reward) > 0
        success = self.credited.all() if regime == "objective" and active else int(np.asarray(self.state.targets.found).sum()) >= 2
        done = bool(timestep.last())
        if success:
            gain = RESCUE_DISCOUNT if self.payoffs.random() < RESCUE_JITTER else 1.0
            payout = self.floor + (1 - self.floor) * gain
        else:
            payout = self.floor if done else 0.0
        return self.read(timestep.observation, regime == "observation" and active), payout, bool(success or done)

    def close(self):
        pass


class FeedbackEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, source):
        spec = FAMILIES[family]
        constructor = {"space_invaders": Invaders, "invaders_unprotected": Invaders,
                       "insert_peg": InsertPeg, "search_and_rescue": Rescue}[family]
        self.task = constructor(Random(source), spec)
        actions = (*range(len(self.task.actions)), FALLBACK)
        features = self.task.encoder.features if hasattr(self.task, "encoder") else 0
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, getattr(self.task, "feedback", ()),
                                           fixed_retreat=spec.baseline, early_exit_floor=floor, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
