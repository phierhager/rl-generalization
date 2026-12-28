"""Independent simulator adapters selected after the seventh learner seal."""

from random import Random

import numpy as np

from wide_transfer.encoding import category, mesh
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.typed_portfolio import NumericalTokens


FAMILIES = {"freeway": Family(160), "reacher": Family(160), "leduc": Family(16, qualified=False)}
SPATIAL = ("freeway",)


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class Freeway:
    def __init__(self, rng):
        from minatar import Environment

        self.rng = rng
        self.env = Environment("freeway")
        self.actions = tuple(self.env.minimal_action_set())
        self.inverse = dict(zip(self.actions, (self.actions[0], *self.actions[:0:-1]), strict=True))
        self.cache = {}

    def read(self, regime, active):
        cells = self.env.state()
        masked = regime == "observation" and active
        if masked:
            cells[..., 2:] = False
        key = masked, np.packbits(cells).tobytes().hex()
        if key not in self.cache:
            self.cache[key] = SpatialToken(category(key), cells.astype(np.uint8))
        return self.cache[key]

    def reset(self, regime, active):
        self.env.seed(self.rng.getrandbits(32))
        self.env.last_action = self.actions[0]
        self.env.reset()
        self.crossings = 0
        return self.read(regime, active)

    def step(self, action, regime, active):
        self.env.sticky_action_prob = 0.35 if regime == "dynamics" and active else 0.1
        if regime == "actions" and active:
            action = self.inverse[action]
        reward, ended = self.env.act(action)
        self.crossings += reward
        required = 2 if regime == "objective" and active else 1
        success = self.crossings >= required
        return self.read(regime, active), float(success), success or ended

    def close(self):
        pass


class Reacher:
    def __init__(self, rng):
        from dm_control import suite

        self.rng = rng
        self.env = suite.load("reacher", "hard", task_kwargs={"random": rng.getrandbits(32)})
        space = self.env.action_spec()
        self.commands = mesh(np.broadcast_to(space.minimum, space.shape), np.broadcast_to(space.maximum, space.shape))
        self.actions = tuple(range(len(self.commands)))
        size = sum(int(np.prod(field.shape)) for field in self.env.observation_spec().values())
        self.encoder = NumericalTokens(np.full(size, -np.inf), np.full(size, np.inf))
        self.feedback = tuple((min(self.actions, key=lambda a: self.commands[a][axis]),
                               max(self.actions, key=lambda a: self.commands[a][axis]))
                              for axis in range(self.commands[0].size))
        self.damping = self.env.physics.model.dof_damping.copy()

    def read(self, observation, regime, active):
        masked = regime == "observation" and active
        values = [np.zeros_like(value) if masked and name == "to_target" else value
                  for name, value in observation.items()]
        return self.encoder.read(np.concatenate(values), revision=masked)

    def change_target(self):
        physics = self.env.physics
        x, y = physics.named.model.geom_pos["target", :2]
        physics.named.model.geom_pos["target", :2] = (-y, x)
        physics.forward()
        self.redirected = True

    def reset(self, regime, active):
        self.env.task.random.seed(self.rng.getrandbits(32))
        self.encoder.reset()
        observation = self.env.reset().observation
        self.redirected = False
        if regime == "objective" and active:
            self.change_target()
            observation = self.env.task.get_observation(self.env.physics)
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        if regime == "objective" and active and not self.redirected:
            self.change_target()
        self.env.physics.model.dof_damping[:] = self.damping * (1.8 if regime == "dynamics" and active else 1.0)
        control = self.commands[action]
        timestep = self.env.step(-control if regime == "actions" and active else control)
        success = timestep.reward > 0
        return self.read(timestep.observation, regime, active), float(success), success or timestep.last()

    def close(self):
        self.env.close()


class Leduc:
    def __init__(self, rng):
        import pyspiel

        self.rng = rng
        self.game = pyspiel.load_game("leduc_poker", {"players": 2})
        self.actions = tuple(range(self.game.num_distinct_actions()))

    def advance(self):
        while not self.state.is_terminal() and self.state.current_player() != 0:
            if self.state.is_chance_node():
                actions, weights = zip(*self.state.chance_outcomes(), strict=True)
                chosen = self.rng.choices(actions, weights, k=1)[0]
            else:
                chosen = self.rng.choice(self.state.legal_actions())
            self.state.apply_action(chosen)

    def read(self):
        return category(self.state.observation_string(0))

    def reset(self, regime, active):
        self.state = self.game.new_initial_state()
        self.advance()
        return self.read()

    def step(self, action, regime, active):
        legal = self.state.legal_actions()
        self.state.apply_action(action if action in legal else min(legal))
        self.advance()
        done = self.state.is_terminal()
        if not done:
            return self.read(), 0.0, False
        value = self.state.returns()[0]
        return self.read(), (float(value > 0) if value else 0.5), True

    def close(self):
        pass


class StructuredEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        constructor = {"freeway": Freeway, "reacher": Reacher, "leduc": Leduc}[family]
        self.task = constructor(Random(seed))
        actions = (*self.task.actions, FALLBACK)
        features = self.task.encoder.features if family == "reacher" else 0
        feedback = self.task.feedback if family == "reacher" else ()
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, feedback,
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0 if spec.qualified or regime == "misdeclared" else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
