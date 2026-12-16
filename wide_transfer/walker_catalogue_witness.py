"""Check whether native gait gains are attainable through the fixed action catalogue."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.available_feedback_panel import AvailableEpisodes, FAMILIES, WALK_TORQUE
from wide_transfer.available_feedback_study import lock
from wide_transfer.available_feedback_witness import WalkerWitness
from wide_transfer.panel import REGIMES
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1049500, 1049564)
ARMS = ("registered", "pulse_dither", "continuous")
FAMILY = "bipedal_walker"
CONTRASTS = 5 * len(ARMS)
AMPLITUDE = .65


class NativeFeedback:
    def __init__(self, task, mode, arm):
        from gymnasium.envs.box2d.bipedal_walker import BipedalWalkerHeuristics

        self.task, self.mode, self.arm = task, mode, arm
        self.gait = BipedalWalkerHeuristics()
        self.gait.a = np.zeros(4)
        self.phase = np.full(4, .5)
        self.scale = WALK_TORQUE if mode == "dynamics" else 1.0

    def action(self):
        wanted = self.gait.step_heuristic(self.task.native_observation)
        if self.arm == "continuous":
            command = np.clip(wanted / self.scale, -1, 1)
            self.task.actions = np.asarray([command[[2, 3, 0, 1]] if self.mode == "actions" else command], dtype=np.float32)
            return 0
        duty = (np.clip(1.5 * wanted / (AMPLITUDE * self.scale), -1, 1) + 1) / 2
        self.phase += duty
        sign = self.phase >= 1
        self.phase %= 1
        if self.mode == "actions":
            sign = sign[[2, 3, 0, 1]]
        return 1 + sum(int(value) << bit for bit, value in enumerate(reversed(sign)))


def trial(regime, draw, arm):
    environment = AvailableEpisodes(FAMILY, regime, 0, f"walker-catalogue-witness:{draw}")
    try:
        world = CheckedTrials(environment)
        horizon, fallback = world.interface.horizon, world.interface.fallback
        world.reset()
        policy = (WalkerWitness(environment.task, regime, horizon) if arm == "registered"
                  else NativeFeedback(environment.task, regime, arm))
        for remaining in range(horizon, 0, -1):
            _, outcome = world.step(policy.action() if remaining > 1 else fallback)
            if outcome.done:
                break
        if world.spent > horizon + 1 or environment.blocked:
            raise ValueError("the walking witness exceeded its registered budget")
        task = environment.task
        traveled = float(task.env.unwrapped.hull.position.x) - task.origin
        return dict(family=FAMILY, regime=regime, draw=draw, arm=arm, value=outcome.reward, steps=world.spent,
                    progress=traveled, gain=outcome.reward > world.interface.fixed_retreat)
    finally:
        environment.close()


def study(regime, output):
    lock()
    rows = [trial(regime, draw, arm) for draw in DRAWS for arm in ARMS]
    floor = FAMILIES[FAMILY].baseline
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        gain = [(row["value"] - floor) / (1 - floor) for row in group]
        cells.append(dict(family=FAMILY, regime=regime, arm=arm, draws=len(group), value=mean(row["value"] for row in group),
                          lower=floor + (1 - floor) * lower_mean(gain, .05 / CONTRASTS), progress=mean(row["progress"] for row in group),
                          gains=sum(row["gain"] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "walker-catalogue-witness.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.regime, args.output)
