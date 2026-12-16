"""Expose protected and unprotected variants of the native Jumanji job shop."""

from functools import cache
from itertools import product
from random import Random

import numpy as np

from wide_transfer.encoding import category
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.spatial_goal import SpatialToken


JOBS, MACHINES, OPERATIONS, MAX_DURATION = 3, 2, 3, 5
HORIZON = 80
COMMANDS = tuple(product(range(JOBS + 1), repeat=MACHINES))
FAMILIES = {"job_shop": Family(HORIZON), "job_shop_unprotected": Family(HORIZON, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


@cache
def kernel():
    import jax
    from jumanji.environments.packing.job_shop.env import JobShop
    from jumanji.environments.packing.job_shop.generator import RandomGenerator

    generator = RandomGenerator(JOBS, MACHINES, OPERATIONS, MAX_DURATION)
    native = JobShop(generator=generator)
    return jax.jit(native.reset), jax.jit(native.step), jax.random.PRNGKey


class Shop:
    actions = tuple(range(len(COMMANDS)))

    def __init__(self, source, protected):
        self.protected = protected
        common_seed = source.partition(":")[2] or source
        self.instance = Random(f"resource-instance:{common_seed}").getrandbits(32)
        self.rng = Random(f"resource-response:{source}")
        self.restart, self.interact, self.key = kernel()
        self.views = {}

    def read(self, observation, regime, active):
        board = np.zeros((JOBS + 1, OPERATIONS, JOBS + 4), dtype=np.int32)
        board[:JOBS, :, 1] = observation.ops_machine_ids
        board[:JOBS, :, 2] = -2 if regime == "observation" and active else observation.ops_durations
        board[:JOBS, :, 3] = observation.ops_mask
        board[JOBS, :, 0] = 2
        board[JOBS, :MACHINES, 0] = 1
        board[JOBS, :MACHINES, 1] = observation.machines_job_ids
        board[JOBS, :MACHINES, 2] = observation.machines_remaining_times
        board[JOBS, :MACHINES, 3:] = observation.action_mask
        key = board.tobytes()
        if key not in self.views:
            if len(self.views) >= 4096:
                self.views.clear()
            self.views[key] = SpatialToken(category(board), board)
        return self.views[key]

    def reset(self, regime, active):
        self.state, transition = self.restart(self.key(np.uint32(self.instance)))
        self.nominal = np.asarray(self.state.ops_durations)
        machines = np.asarray(self.state.ops_machine_ids)
        loads = np.where(self.nominal > 0, self.nominal, 0)
        self.job_loads = loads.sum(axis=1)
        self.machine_loads = [loads[machines == machine].sum() for machine in range(MACHINES)]
        self.realized = self.nominal.copy()
        return self.read(transition.observation, regime, active)

    def delayed_durations(self, command):
        durations = self.nominal.copy()
        mask = np.asarray(self.state.action_mask)
        operations = np.asarray(self.state.ops_mask).argmax(axis=1)
        if np.all(mask[np.arange(MACHINES), command]):
            for job in command:
                if job != JOBS and self.rng.random() < 0.25:
                    operation = operations[job]
                    durations[job, operation] += 3
                    self.realized[job, operation] = durations[job, operation]
        return durations

    def terminal_gain(self, total_completion):
        starts = np.asarray(self.state.scheduled_times)
        completion = np.where(starts >= 0, starts + self.realized, 0).max(axis=1)
        if total_completion:
            return self.job_loads.sum() / completion.sum()
        return max(self.job_loads.max(), max(self.machine_loads)) / completion.max()

    def step(self, action, regime, active):
        if regime == "actions" and active:
            action = (action + 1) % len(COMMANDS)
        command = np.asarray(COMMANDS[action], dtype=np.int32)
        state = self.state
        if regime == "dynamics" and active and np.any(command != JOBS):
            state = state.replace(ops_durations=self.delayed_durations(command))
        self.state, transition = self.interact(state, command)
        observation = transition.observation._replace(ops_durations=self.nominal)
        self.state = self.state.replace(ops_durations=self.nominal)
        token = self.read(observation, regime, active)
        if not bool(transition.last()):
            return token, 0.0, False
        if float(transition.reward) < -1:
            return token, 0.25 if self.protected else 0.0, True
        gain = self.terminal_gain(regime == "objective" and active)
        return token, 0.25 + 0.75 * float(gain), True

    def close(self):
        pass


class ResourceEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, source):
        spec = FAMILIES[family]
        self.task = Shop(source, spec.qualified)
        actions = (*self.task.actions, FALLBACK)
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, fixed_retreat=spec.baseline,
                                           early_exit_floor=floor, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
