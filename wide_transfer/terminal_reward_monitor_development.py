"""Check whether a terminal outcome still predicts its protected payout."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer.action_geometry_development import ridge
from wide_transfer.availability_structure_development import WORLDS
from wide_transfer.certified_available_feedback import restore
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.core import episode
from wide_transfer.goal_probe_development import CALIBRATION, MINIMUM, source_fit
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import EDIT, LAUNCH, TIMELY, PublicFeatures
from wide_transfer.public_readout_development import expose_public
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_available_feedback import verify_available_feedback


DRAWS = range(1052700, 1052708)
SHARDS = 4
DEVELOPMENT = 4096
ARMS = ("lower_return", "two_sided_return", "terminal_state", "conditional_payout")


@dataclass(frozen=True)
class Endpoint:
    observation: int
    action: int
    age: float
    payout: float


def endpoint(trial, horizon, fallback):
    _, action, outcome = trial.trace[-1]
    previous = trial.trace[-2][2].observation if len(trial.trace) > 1 else trial.observation
    observed = previous if action == fallback else outcome.observation
    return Endpoint(observed, action, len(trial.trace) / horizon, float(trial.returned))


class TerminalScores:
    def __init__(self, endpoints, floor):
        states = [last.observation for last in endpoints]
        self.features = PublicFeatures(states)
        self.actions = np.asarray(sorted({last.action for last in endpoints}))
        self.center = self.features(states).mean(axis=0)
        self.floor = floor
        values = np.asarray([last.payout for last in endpoints])
        self.mean_return = float(values.mean())
        design = self.design(endpoints)
        self.coefficients = None
        for fold in (0, 1):
            learn, assess = slice(fold, None, 2), slice(1 - fold, None, 2)
            model = ridge(design[learn], values[learn], 4.0)
            error = np.square(np.clip(design[assess] @ model, floor, 1) - values[assess]).mean()
            ordinary = np.square(values[learn].mean() - values[assess]).mean()
            if error >= ordinary:
                return
        self.coefficients = ridge(design, values, 4.0)

    def design(self, endpoints):
        values = self.features([last.observation for last in endpoints])
        categories = np.asarray([last.action for last in endpoints])[:, None] == self.actions
        return np.column_stack((np.ones(len(endpoints)), values, [last.age for last in endpoints], categories))

    def scores(self, endpoints):
        values = np.asarray([last.payout for last in endpoints])
        readout = self.features([last.observation for last in endpoints])
        distance = np.abs(readout - self.center).mean(axis=1)
        overall = np.abs(values - self.mean_return)
        estimate = self.mean_return if self.coefficients is None else np.clip(self.design(endpoints) @ self.coefficients,
                                                                            self.floor, 1.0)
        return np.column_stack((1 - values, overall, distance, np.abs(values - estimate)))


def run_trials(make, family, mode, change, seed, record, budget, fixed):
    environment = make(family, mode, change, seed)
    try:
        if environment.interface.features:
            expose_public(environment)
        world = CheckedTrials(environment)
        horizon, fallback = world.interface.horizon, world.interface.fallback
        cap = horizon + 1
        stop_after = budget // cap if fixed else budget
        controller = restore(record, horizon) if record is not None else None
        sequence, prefix = [], []
        while controller is not None and world.spent + cap <= budget and len(sequence) < stop_after:
            trial = episode(world, budget, controller)
            last = endpoint(trial, horizon, fallback)
            sequence.append((world.spent, last))
            if world.spent <= change:
                prefix.append((trial.start, world.spent, int(last.observation), last.action, last.payout))
        reference = Controller(Representation(), fallback)
        while world.spent < budget:
            episode(world, budget, reference)
        if environment.blocked or world.spent != budget:
            raise ValueError("the terminal evidence stream exceeded its protected limits")
        return sequence, identifier(prefix), world.interface.fixed_retreat
    finally:
        environment.close()


def case(family, draw):
    make = WORLDS[family]
    seed = f"terminal-reward:{family}:{draw}"
    change = Random(f"change:{seed}").randint(*EDIT)
    key, record = source_fit(make, family, seed)
    development, _, floor = run_trials(make, family, "stationary", 0, f"development:{seed}", record, DEVELOPMENT, True)
    initial, _, _ = run_trials(make, family, "stationary", 0, f"calibration:{seed}", record, CALIBRATION, True)
    features = TerminalScores([last for _, last in development], floor) if len(development) >= 2 * MINIMUM else None
    reference = features.scores([last for _, last in initial]) if features is not None and len(initial) >= MINIMUM else None
    same = None
    for mode in REGIMES:
        sequence, digest, _ = run_trials(make, family, mode, change, f"monitor:{seed}", record, LAUNCH, False)
        if mode == "stationary":
            same = digest
        if digest != same:
            raise ValueError("an edited trajectory differed from its matched pre-edit prefix")
        scores = features.scores([last for _, last in sequence]) if reference is not None and sequence else ()
        for column, arm in enumerate(ARMS):
            alarm = None
            if reference is not None:
                ranks = SequentialRanks(f"rank:{seed}", reference[:, column])
                for (time, _), row in zip(sequence, scores, strict=True):
                    if ranks.observe(float(row[column])) >= 20:
                        alarm = time
                        break
            correct = alarm is not None and mode != "stationary" and alarm > change
            yield dict(family=family, regime=mode, arm=arm, draw=draw, candidate=key or "", prefix=digest,
                       development=len(development), calibration=len(initial), assessed=len(sequence),
                       conditional=features is not None and features.coefficients is not None, alarm_time=alarm,
                       calibrated=reference is not None, delay=alarm - change if correct else None,
                       false_alarm=alarm is not None and (mode == "stationary" or alarm <= change),
                       timely=bool(correct and alarm - change <= TIMELY))


def study(family, shard, output):
    lock_live()
    lock_feedback()
    verify_available_feedback()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        delays = [row["delay"] for row in group if row["delay"] is not None]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), alarms=len(delays),
                          **{f: sum(row[f] for row in group) for f in ("conditional", "calibrated", "false_alarm", "timely")},
                          **{f: mean(row[f] for row in group) for f in ("development", "calibration", "assessed")},
                          delay=mean(delays) if delays else None))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "terminal-reward-monitor.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
