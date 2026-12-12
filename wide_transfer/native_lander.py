"""Wrap native continuous landings with delayed payouts and optional protection."""

from itertools import product
from random import Random

import numpy as np

from wide_transfer.typed_portfolio import NumericalTokens


HORIZON = 260
LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)
COMMANDS = tuple(product(LEVELS, repeat=2))
LANDING_LIMIT = 0.15
RIGHT_TARGET = 0.025


class ContinuousLander:
    actions = tuple(range(len(COMMANDS)))
    feedback = ((COMMANDS.index((-1.0, 0.0)), COMMANDS.index((1.0, 0.0))),
                (COMMANDS.index((0.0, -1.0)), COMMANDS.index((0.0, 1.0))))

    def __init__(self, source, protected, baseline):
        import gymnasium as gym

        self.rng = Random(source)
        self.protected, self.baseline = protected, baseline
        self.env = gym.make("LunarLander-v3", continuous=True, enable_wind=True,
                            wind_power=0.0, turbulence_power=0.0, max_episode_steps=HORIZON)
        self.native = self.env.unwrapped
        self.controls = np.asarray(COMMANDS, dtype=np.float32)
        space = self.env.observation_space
        self.encoder = NumericalTokens(space.low, space.high)

    def read(self, observation, regime, active):
        self.latest = observation
        altered = regime == "observation" and active
        if altered:
            observation = observation.copy()
            observation[[2, 3, 5]] = 0.0
        return self.encoder.read(observation, revision=altered)

    def reset(self, regime, active):
        self.native.enable_wind = True
        self.native.wind_power, self.native.turbulence_power = 0.0, 0.0
        self.encoder.reset()
        observation, _ = self.env.reset(seed=self.rng.getrandbits(32))
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        windy = regime == "dynamics" and active
        self.native.enable_wind = windy
        self.native.wind_power, self.native.turbulence_power = (15.0, 1.5) if windy else (0.0, 0.0)
        controls = self.controls[action]
        if regime == "actions" and active:
            controls = controls * np.array((1.0, -1.0), dtype=np.float32)
        observation, _, terminal, timeout, _ = self.env.step(controls)
        token = self.read(observation, regime, active)
        if not (terminal or timeout):
            return token, 0.0, False
        x = float(observation[0])
        within_target = RIGHT_TARGET <= x <= LANDING_LIMIT if regime == "objective" and active else abs(x) <= LANDING_LIMIT
        landed = (terminal and not self.native.game_over and not self.native.lander.awake
                  and observation[6] > 0 and observation[7] > 0 and within_target)
        if landed:
            return token, 1.0, True
        return token, self.baseline if self.protected else 0.0, True

    def close(self):
        self.env.close()
