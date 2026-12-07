"""Test frozen action-availability discovery on native budgeted subset selection."""

from functools import cache
from itertools import product
from random import Random

import numpy as np

from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.typed_portfolio import NumericalTokens


ITEMS, CAPACITY, COST_MULTIPLIER = 8, 2.0, 1.25
DISCOUNT_PROB, DISCOUNT = .20, .90
FAMILIES = {"knapsack": Family(ITEMS + 1), "knapsack_unprotected": Family(ITEMS + 1, qualified=False)}
SUBSETS = np.asarray(list(product((False, True), repeat=ITEMS)))


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


def oracle_upper(family, mode, _draw):
    floor = FAMILIES[family].baseline
    return 1.0 if mode != "dynamics" else floor + (1 - floor) * (1 - DISCOUNT_PROB * (1 - DISCOUNT))


def objective(values, squared):
    return np.square(values) if squared else values


def best_subset(weights, values):
    feasible = SUBSETS @ weights <= CAPACITY
    utility = SUBSETS @ values
    index = int(np.where(feasible, utility, -1.0).argmax())
    return SUBSETS[index], utility[index]


@cache
def native_kernel():
    import jax
    from jumanji.environments.packing.knapsack.env import Knapsack
    from jumanji.environments.packing.knapsack.generator import RandomGenerator
    from jumanji.environments.packing.knapsack.reward import SparseReward

    native = Knapsack(RandomGenerator(num_items=ITEMS, total_budget=CAPACITY), SparseReward())

    @jax.jit
    def changed(state):
        changed_state = state.replace(weights=state.weights * COST_MULTIPLIER)
        return changed_state, native._state_to_observation(changed_state)

    return jax.jit(native.reset), jax.jit(native.step), changed, jax.random.PRNGKey


class KnapsackTask:
    actions = tuple(range(ITEMS))

    def __init__(self, rng, spec):
        self.rng, self.protected, self.floor = rng, spec.qualified, spec.baseline
        self.payoffs = Random(rng.getrandbits(64))
        self.restart, self.interact, self.reweight, self.key = native_kernel()
        self.encoder = NumericalTokens(np.zeros(4 * ITEMS), np.r_[np.full(ITEMS, COST_MULTIPLIER), np.ones(3 * ITEMS)])

    def read(self, masked):
        observation = self.observation
        values = np.zeros(ITEMS) if masked else observation.values
        return self.encoder.read(np.r_[observation.weights, values, observation.packed_items, observation.action_mask],
                                 revision=masked)

    def apply_dynamics(self, regime, active):
        if regime == "dynamics" and active and not self.reweighted:
            self.state, self.observation = self.reweight(self.state)
            self.reweighted = True

    def reset(self, regime, active):
        self.encoder.reset()
        self.reweighted = False
        self.state, timestep = self.restart(self.key(np.uint32(self.rng.getrandbits(32))))
        self.observation = timestep.observation
        self.apply_dynamics(regime, active)
        return self.read(regime == "observation" and active)

    def step(self, index, regime, active):
        self.apply_dynamics(regime, active)
        index = (3 * index + 1) % ITEMS if regime == "actions" and active else index
        valid = bool(self.observation.action_mask[index])
        self.state, timestep = self.interact(self.state, index)
        self.observation = timestep.observation
        done = bool(timestep.last())
        if not done:
            payout = 0.0
        elif valid:
            values = objective(np.asarray(self.state.values, dtype=float), regime == "objective" and active)
            _, optimum = best_subset(np.asarray(self.state.weights, dtype=float), values)
            attained = float(np.asarray(self.state.packed_items) @ values)
            gain = min(1.0, attained / optimum) if optimum > 0 else 0.0
            if self.reweighted and self.payoffs.random() < DISCOUNT_PROB:
                gain *= DISCOUNT
            payout = self.floor + (1 - self.floor) * gain
        else:
            payout = self.floor if self.protected else 0.0
        return self.read(regime == "observation" and active), float(payout), done

    def close(self):
        pass


class KnapsackEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.task = KnapsackTask(Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features,
                                           fixed_retreat=spec.baseline, early_exit_floor=floor,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
