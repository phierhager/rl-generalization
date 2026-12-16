"""Compare unsupported-action retreat with observation-blind retreat on the same clock."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.core import episode
from wide_transfer.inventory_panel import FAMILY as INVENTORY, InventoryEpisodes
from wide_transfer.inventory_study import lock
from wide_transfer.replanning_fit import ReplanningFit, restore
from wide_transfer.replanning_panel import ReplanningEpisodes
from wide_transfer.stochastic_decisions import run
from wide_transfer.stochastic_panel import StochasticEpisodes
from wide_transfer.top_spin_support_ablation import checkpoint
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {INVENTORY: InventoryEpisodes, "hungarian_rings": ReplanningEpisodes, "maze": StochasticEpisodes}
REGIMES = ("stationary", "dynamics", "observation", "actions")
ARMS = ("unrestricted", "unsupported_retreat", "clock_retreat")
DRAWS = range(999040, 999048)
SHARDS = 2
CALIBRATION_RESETS = 32
TEST_RESETS = 40


class RecordPairs:
    def __init__(self, world):
        self.world, self.interface = world, world.interface
        self.history = []

    @property
    def spent(self):
        return self.world.spent

    @property
    def blocked(self):
        return self.world.blocked

    def reset(self):
        self.observation = self.world.reset()
        return self.observation

    def step(self, action):
        before = self.spent
        executed, result = self.world.step(action)
        if executed != self.interface.fallback:
            self.history.append((before, int(self.observation), executed))
        self.observation = result.observation
        return executed, result

    def truncate(self):
        self.world.truncate()


class Censored(CheckedTrials):
    def __init__(self, world, support, age):
        super().__init__(world)
        self.support, self.age = support, age
        self.clock, self.stopped = 0, None

    def reset(self):
        self.observation = super().reset()
        return self.observation

    def step(self, action):
        live = action != self.interface.fallback
        missing = self.support is not None and (int(self.observation), action) not in self.support
        if live and (missing or self.age == self.clock):
            self.stopped = self.clock
            action = self.interface.fallback
        executed, result = super().step(action)
        self.observation = result.observation
        self.clock += 1
        return executed, result


def evaluate(make, family, mode, source, policy, support=None, age=None):
    simulator = make(family, mode, 0, source)
    try:
        world = Censored(simulator, support, age)
        horizon = world.interface.horizon
        trial = episode(world, horizon + 1, restore(policy, horizon))
        if simulator.blocked or simulator.spent > horizon + 1:
            raise ValueError("the support comparison violated the frozen interaction contract")
        return trial, world.stopped
    finally:
        simulator.close()


def return_at_stop(make, family, mode, source, policy, support, age, baseline):
    result, stopped = evaluate(make, family, mode, source, policy, support, age)
    reference, _ = baseline
    if result.observation != reference.observation:
        raise ValueError("the three scoring policies did not share a reset observation")
    if stopped is None and result.trace != reference.trace:
        raise ValueError("an episode without a retreat changed its scored trajectory")
    prefix = len(reference.trace) if stopped is None else stopped
    if result.trace[:prefix] != reference.trace[:prefix]:
        raise ValueError("a support restriction changed decisions before its retreat")
    return result.returned, stopped


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"support-timing:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    source = make(family, mode, switch, f"learning:{seed}")
    recording = RecordPairs(source)
    try:
        learner = run(recording, f"learner:{seed}", TOTAL, fit_factory=partial(ReplanningFit, previous={}, archives={}))
        if learner["spent"] != TOTAL or learner["blocked"]:
            raise ValueError("the sealed support source violated its interaction cap")
        key, release = checkpoint(learner, mode, switch)
        policy = learner["records"].get(key)
        floor = source.interface.fixed_retreat
    finally:
        source.close()
    observations = {(observation, action) for time, observation, action in recording.history if time < release}
    row = dict(family=family, regime=mode, draw=draw, deployed=policy is not None, observed_pairs=len(observations),
               cut_rate=0.0, proposed_cut_rate=None, mean_cut_age=None, value=floor)
    if policy is None:
        for arm in ARMS:
            yield dict(row, arm=arm)
        return
    ages = [evaluate(make, family, mode, f"calibration-{reset}:{seed}", policy, observations)[1]
            for reset in range(CALIBRATION_RESETS)]
    rng = Random(f"stop-randomization:{seed}")
    plans = [rng.choice(ages) for _ in range(TEST_RESETS)]
    scored = {arm: [] for arm in ARMS}
    for reset, stop in enumerate(plans):
        # The prefix selects the random stream while the registered layout uses the suffix.
        name = f"scoring-{reset}:{seed}"
        baseline = evaluate(make, family, mode, name, policy)
        scored["unrestricted"].append((baseline[0].returned, None))
        scored["unsupported_retreat"].append(return_at_stop(make, family, mode, name, policy, observations, None, baseline))
        scored["clock_retreat"].append(return_at_stop(make, family, mode, name, policy, None, stop, baseline))
    for arm, values in scored.items():
        applied = [age for _, age in values if age is not None]
        proposal_rate = mean(stop is not None for stop in plans) if arm == "clock_retreat" else None
        yield dict(row, arm=arm, cut_rate=len(applied) / TEST_RESETS, proposed_cut_rate=proposal_rate,
                   mean_cut_age=mean(applied) if applied else None, value=mean(value for value, _ in values))


def study(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            ages = [row["mean_cut_age"] for row in group if row["mean_cut_age"] is not None]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), deployed=sum(row["deployed"] for row in group),
                              mean_cut_age=mean(ages) if ages else None,
                              **{field: mean(row[field] for row in group) for field in ("observed_pairs", "cut_rate", "value")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "support-timing.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
