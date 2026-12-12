"""Native packing, interception, and three-dimensional control after the source freeze."""

from functools import cache
from itertools import product
from random import Random

import numpy as np

from wide_transfer.encoding import category
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.typed_portfolio import NumericalTokens


PACK_ITEMS, PACK_SPACES = 6, 4
PACKING_JITTER, PACKING_DISCOUNT = 0.25, 0.90
FAMILIES = {"bin_pack": Family(8), "breakout": Family(120), "fish_swim": Family(180),
            "breakout_unprotected": Family(120, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


def oracle_upper(family, _regime, _draw):
    floor = FAMILIES[family].baseline
    if family == "bin_pack":
        return floor + (1 - floor) * (1 - PACKING_JITTER * (1 - PACKING_DISCOUNT))
    return 1.0


@cache
def packing_kernel():
    import jax
    from jumanji.environments.packing.bin_pack.env import BinPack
    from jumanji.environments.packing.bin_pack.generator import RandomGenerator
    from jumanji.environments.packing.bin_pack.reward import SparseReward

    generator = RandomGenerator(max_num_items=PACK_ITEMS, max_num_ems=24, split_num_same_items=2)
    native = BinPack(generator=generator, obs_num_ems=PACK_SPACES, reward_fn=SparseReward())
    return jax.jit(native.reset), jax.jit(native.step), jax.random.PRNGKey


class Packing:
    actions = tuple(product(range(PACK_SPACES), range(PACK_ITEMS)))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.payouts = Random(rng.getrandbits(64))
        self.restart, self.interact, self.key = packing_kernel()
        width = 7 * PACK_SPACES + 5 * PACK_ITEMS + len(self.actions)
        self.encoder = NumericalTokens(np.zeros(width), np.ones(width))

    def read(self, observation, masked):
        space = observation.ems
        spaces = np.r_[space.x1, space.x2, space.y1, space.y2, space.z1, space.z2]
        items = np.concatenate(observation.items)
        if masked:
            spaces = np.zeros_like(spaces)
        values = np.r_[spaces, items, observation.ems_mask, observation.items_mask, observation.items_placed,
                       np.asarray(observation.action_mask).ravel()]
        return self.encoder.read(values, revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        self.state, transition = self.restart(self.key(np.uint32(self.rng.getrandbits(32))))
        return self.read(transition.observation, regime == "observation" and active)

    def step(self, action, regime, active):
        space, item = self.actions[action]
        if regime == "actions" and active:
            item = (item + 1) % PACK_ITEMS
        if regime == "dynamics" and active and self.rng.random() < 0.12:
            space = (space + 1) % PACK_SPACES
        self.state, transition = self.interact(self.state, np.asarray((space, item), dtype=np.int32))
        public = self.read(transition.observation, regime == "observation" and active)
        if not bool(transition.last()):
            return public, 0.0, False
        if bool(transition.extras["invalid_action"]):
            return public, self.floor, True
        key = "ratio_packed_items" if regime == "objective" and active else "volume_utilization"
        gain = float(np.clip(transition.extras[key], 0, 1))
        if self.payouts.random() < PACKING_JITTER:
            gain *= PACKING_DISCOUNT
        return public, self.floor + (1 - self.floor) * gain, True

    def close(self):
        pass


class Breakout:
    def __init__(self, rng, spec):
        from minatar import Environment

        self.env = Environment("breakout", difficulty_ramping=False)
        self.rng, self.floor, self.protected = rng, spec.baseline, spec.qualified
        self.actions = tuple(self.env.minimal_action_set())
        self.tokens = {}

    def read(self, masked):
        board = self.env.state().astype(np.uint8)
        if masked:
            board[:, :, 2] = 0
        key = board.tobytes()
        if key not in self.tokens:
            if len(self.tokens) >= 8192:
                self.tokens.clear()
            self.tokens[key] = SpatialToken(category(board), board)
        return self.tokens[key]

    def reset(self, regime, active):
        self.env.seed(self.rng.getrandbits(32))
        self.env.last_action = self.actions[0]
        self.env.reset()
        self.hits = self.right_hits = 0
        return self.read(regime == "observation" and active)

    def step(self, action, regime, active):
        if regime == "actions" and active:
            action = (0, 2, 1)[action]
        self.env.sticky_action_prob = 0.25 if regime == "dynamics" and active else 0.10
        reward, done = self.env.act(self.actions[action])
        if reward:
            self.hits += 1
            self.right_hits += self.env.env.ball_x >= 5
        success = self.right_hits >= 2 if regime == "objective" and active else self.hits >= 3
        payout = 1.0 if success else (self.floor if self.protected else 0.0) if done else 0.0
        return self.read(regime == "observation" and active), payout, bool(success or done)

    def close(self):
        pass


class Fish:
    def __init__(self, rng, spec):
        from dm_control import suite

        self.rng, self.floor = rng, spec.baseline
        self.env = suite.load("fish", "swim", task_kwargs={"random": rng.getrandbits(32)})
        space = self.env.action_spec()
        center = (space.maximum + space.minimum) / 2
        axes = np.eye(center.size) * (space.maximum - center)
        self.actions = (center, *(center + level * axis for axis in axes for level in (-1.0, -0.5, 0.5, 1.0)))
        self.feedback = tuple((1 + 4 * i, 4 + 4 * i) for i in range(center.size))
        width = sum(int(np.prod(field.shape)) for field in self.env.observation_spec().values())
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))
        self.viscosity = self.env.physics.model.opt.viscosity
        self.density = self.env.physics.model.opt.density
        self.radius = self.env.physics.named.model.geom_size[["mouth", "target"], 0].sum()

    def read(self, observation, masked):
        fields = [np.atleast_1d(value) if name != "velocity" or not masked else np.zeros_like(value)
                  for name, value in observation.items()]
        return self.encoder.read(np.concatenate(fields), revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        self.env.task.random.seed(self.rng.getrandbits(32))
        return self.read(self.env.reset().observation, regime == "observation" and active)

    def step(self, action, regime, active):
        command = self.actions[action]
        if regime == "actions" and active:
            command = -np.roll(command, 1)
        physics = self.env.physics
        drag = 1.5 if regime == "dynamics" and active else 1.0
        physics.model.opt.viscosity = drag * self.viscosity
        physics.model.opt.density = drag * self.density
        transition = self.env.step(command)
        goal = regime == "objective" and active
        success = (np.linalg.norm(physics.mouth_to_target()) <= self.radius * (0.75 if goal else 1)
                   and physics.upright() >= (0.60 if goal else 0.0))
        done = bool(transition.last())
        payout = 1.0 if success else self.floor if done else 0.0
        return self.read(transition.observation, regime == "observation" and active), payout, bool(success or done)

    def close(self):
        self.env.close()


class LiveResponseEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, source):
        spec = FAMILIES[family]
        constructor = {"bin_pack": Packing, "breakout": Breakout, "breakout_unprotected": Breakout, "fish_swim": Fish}[family]
        self.task = constructor(Random(source), spec)
        actions = (*range(len(self.task.actions)), FALLBACK)
        features = self.task.encoder.features if hasattr(self.task, "encoder") else 0
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, getattr(self.task, "feedback", ()),
                                           fixed_retreat=spec.baseline, early_exit_floor=floor, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
