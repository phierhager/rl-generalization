"""Native box pushing, contact locomotion, and delayed early-loss controls."""

from functools import cache
from hashlib import sha256
from os import environ
from pathlib import Path
from random import Random
from urllib.request import urlopen

import numpy as np

from wide_transfer.encoding import category, mesh
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.typed_portfolio import NumericalTokens


BOXOBAN_COMMIT = "78011d8c86ad423bfb2e1005012393b4c3c24409"
BOXOBAN_URL = f"https://raw.githubusercontent.com/google-deepmind/boxoban-levels/{BOXOBAN_COMMIT}/unfiltered/test/000.txt"
BOXOBAN_SHA256 = "272928a4e7c185fdf84daa523b298750b6ff08703cb0c20d3be7eff93acc5256"
FAMILIES = {"boxoban": Family(150), "cheetah": Family(192), "tetris": Family(40, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


@cache
def boxoban_levels():
    local = environ.get("WIDE_BOXOBAN_LEVELS")
    if local is None:
        with urlopen(BOXOBAN_URL, timeout=30) as response:
            data = response.read()
    else:
        data = Path(local).read_bytes()
    if sha256(data).hexdigest() != BOXOBAN_SHA256:
        raise ValueError("Boxoban test archive checksum changed")
    blocks = tuple(tuple(block.splitlines()[1:]) for block in data.decode("ascii").strip("\n").split("\n\n"))
    if len(blocks) != 1000 or any(len(rows) != 10 or any(len(line) != 10 for line in rows) for rows in blocks):
        raise ValueError("invalid Boxoban test archive")
    return blocks


@cache
def boxoban_kernel(horizon):
    import jax
    from jumanji.environments.routing.sokoban.env import Sokoban
    from jumanji.environments.routing.sokoban.generator import ToyGenerator
    from jumanji.environments.routing.sokoban.reward import SparseReward

    native = Sokoban(generator=ToyGenerator(), reward_fn=SparseReward(), time_limit=horizon)
    return jax.jit(native.step), jax.jit(native._state_to_observation), jax.random.PRNGKey


class Boxoban:
    actions = tuple(range(4))

    def __init__(self, source, spec):
        from jumanji.environments.routing.sokoban.generator import convert_level_to_array
        from jumanji.environments.routing.sokoban.types import State

        self.rng = Random(source)
        self.interact, self.observe, self.key = boxoban_kernel(spec.horizon)
        instance = Random(f"boxoban-instance:{source.partition(':')[2] or source}")
        self.level = instance.randrange(len(boxoban_levels()))
        self.fixed, self.variable = convert_level_to_array(boxoban_levels()[self.level])
        coordinates = np.argwhere(np.asarray(self.variable) == 3)
        self.initial = State(key=self.key(0), fixed_grid=self.fixed, variable_grid=self.variable,
                             agent_location=coordinates[0].astype(np.int32), step_count=np.int32(0))
        self.views = {}

    def read(self, observation, regime, active):
        board = np.array(observation.grid, dtype=np.int32)
        if regime == "observation" and active:
            board[2:8, 4:6, :] = -1
        key = board.tobytes()
        if key not in self.views:
            if len(self.views) >= 4096:
                self.views.clear()
            self.views[key] = SpatialToken(category(board), board)
        return self.views[key]

    def reset(self, regime, active):
        self.state = self.initial.replace(key=self.key(np.uint32(self.rng.getrandbits(32))))
        return self.read(self.observe(self.state), regime, active)

    def step(self, action, regime, active):
        if regime == "dynamics" and active and self.rng.random() < 0.15:
            action = self.rng.randrange(len(self.actions))
        if regime == "actions" and active:
            action = (action + 1) % len(self.actions)
        self.state, transition = self.interact(self.state, np.int32(action))
        target = 1.0 if regime == "objective" and active else 0.75
        success = float(transition.extras["prop_correct_boxes"]) >= target
        return self.read(transition.observation, regime, active), float(success), success or bool(transition.last())

    def close(self):
        pass


class Cheetah:
    distance = 2.0

    def __init__(self, source, spec):
        from dm_control import suite

        self.rng = Random(source)
        self.env = suite.load("cheetah", "run", task_kwargs={"random": self.rng.getrandbits(32)})
        bounds = self.env.action_spec()
        self.controls = mesh(np.broadcast_to(bounds.minimum, bounds.shape), np.broadcast_to(bounds.maximum, bounds.shape))
        self.actions = tuple(range(len(self.controls)))
        matrix = np.asarray(self.controls)
        self.feedback = tuple(zip(matrix.argmin(axis=0).tolist(), matrix.argmax(axis=0).tolist(), strict=True))
        size = sum(int(np.prod(field.shape)) for field in self.env.observation_spec().values())
        self.encoder = NumericalTokens(np.full(size, -np.inf), np.full(size, np.inf))
        ground = self.env.physics.model.name2id("ground", "geom")
        self.ground = self.env.physics.model.geom_friction[ground]
        self.friction = self.ground.copy()

    def read(self, observation, regime, active):
        masked = regime == "observation" and active
        values = [np.zeros_like(value) if masked and field == "velocity" else value for field, value in observation.items()]
        return self.encoder.read(np.concatenate(values), revision=masked)

    def reset(self, regime, active):
        self.ground[:] = self.friction
        self.env.task.random.seed(self.rng.getrandbits(32))
        self.encoder.reset()
        observation = self.env.reset().observation
        self.origin = float(self.env.physics.named.data.qpos["rootx"])
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        changed = regime == "dynamics" and active
        self.ground[:] = (0.55 if changed else 1.0) * self.friction
        control = self.controls[action]
        if changed and self.rng.random() < 0.08:
            control = self.controls[0]
        if regime == "actions" and active:
            control = np.roll(control, 1)
        transition = self.env.step(control)
        direction = -1 if regime == "objective" and active else 1
        progress = direction * (float(self.env.physics.named.data.qpos["rootx"]) - self.origin)
        success = progress >= self.distance
        return self.read(transition.observation, regime, active), float(success), success or transition.last()

    def close(self):
        self.env.close()


@cache
def tetris_kernel(horizon):
    import jax
    from jumanji.environments.packing.tetris.env import Tetris

    native = Tetris(num_rows=8, num_cols=8, time_limit=horizon)
    commands = tuple(np.asarray(index, dtype=np.int32) for index in np.ndindex(4, 5))
    return jax.jit(native.reset), jax.jit(native.step), jax.random.PRNGKey, commands


class TetrisPlacement:
    def __init__(self, source, spec):
        self.rng = Random(source)
        self.restart, self.interact, self.key, self.commands = tetris_kernel(spec.horizon)
        self.actions = tuple(range(len(self.commands)))

    def read(self, observation):
        board = np.vstack((observation.grid, np.pad(observation.tetromino, ((0, 0), (0, 4)))))
        return SpatialToken(category(board), board)

    def reset(self, regime, active):
        self.state, transition = self.restart(self.key(np.uint32(self.rng.getrandbits(32))))
        return self.read(transition.observation)

    def step(self, action, regime, active):
        self.state, transition = self.interact(self.state, self.commands[action])
        success = float(self.state.score) >= 8
        return self.read(transition.observation), float(success), success or bool(transition.last())

    def close(self):
        pass


class ArchiveEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, source):
        spec = FAMILIES[family]
        construct = {"boxoban": Boxoban, "cheetah": Cheetah, "tetris": TetrisPlacement}
        self.task = construct[family](source, spec)
        actions = (*self.task.actions, FALLBACK)
        features = self.task.encoder.features if family == "cheetah" else 0
        feedback = self.task.feedback if family == "cheetah" else ()
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, feedback,
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0 if spec.qualified or regime == "misdeclared" else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
