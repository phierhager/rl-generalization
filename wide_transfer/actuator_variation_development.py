"""Isolate reset-level actuator variation while keeping the simulator and resets fixed."""

import argparse
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.episode_response_development import NumericalEpisodes
from wide_transfer.program_bank_development import collect, evaluate_programs


FAMILY = "point_mass"
DRAWS = range(899890, 899898)
SHARDS = 2
ARMS = ("native_reset_law", "fixed_actuator_map")


class FixedActuators(NumericalEpisodes):
    def __init__(self, family, seed, capture=False, *, mapping):
        super().__init__(family, seed, capture)
        self.mapping = mapping

    def reset(self):
        observation = super().reset()
        self.world.task.env.physics.model.wrap_prm[:] = self.mapping
        self.world.task.env.physics.forward()
        return observation


def native_mapping(seed):
    source = NumericalEpisodes(FAMILY, f"native-map:{seed}")
    try:
        source.reset()
        return source.world.task.env.physics.model.wrap_prm.copy()
    finally:
        source.close()


def case(draw):
    seed = f"actuator-variation:{draw}"
    factories = (NumericalEpisodes, partial(FixedActuators, mapping=native_mapping(seed)))
    reset_signature = None
    for arm, factory in zip(ARMS, factories, strict=True):
        paths, starts, rewards, _, interactions, baseline = collect(factory, FAMILY, f"training:{seed}")
        evaluation_starts, values = evaluate_programs(factory, FAMILY, f"evaluation:{seed}", paths)
        if reset_signature is None:
            reset_signature = (starts, evaluation_starts)
        else:
            if not np.array_equal(starts, reset_signature[0]) or not np.array_equal(evaluation_starts, reset_signature[1]):
                raise ValueError("the ablation must keep the observed resets paired")
        positives = np.flatnonzero(rewards > baseline)
        yield dict(draw=draw, arm=arm, programs=len(paths), protected_spent=interactions, positive_programs=len(positives),
                   bank_oracle=float(values.max(axis=1).mean()), bank_best_fixed=float(values.mean(axis=0).max()),
                   positive_oracle=float(values[:, positives].max(axis=1).mean()) if len(positives) else baseline)


def develop(shard, output):
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        summary.append(dict(arm=arm, draws=len(selected), **{name: mean(row[name] for row in selected)
            for name in ("protected_spent", "programs", "positive_programs", "bank_oracle", "bank_best_fixed", "positive_oracle")}))
    write_csv(output / "actuator-variation.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.shard, args.output)
