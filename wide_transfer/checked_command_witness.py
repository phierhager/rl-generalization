"""Evaluate independent known-mechanism controllers on the new native draws."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.checked_command_native_games import SEAQUEST_POINTS, nim_oracle
from wide_transfer.checked_command_native_lqr import LqrWitness
from wide_transfer.checked_command_panel import FAMILIES, NativeEpisodes, regimes
from wide_transfer.checked_command_panel_lock import lock
from wide_transfer.panel import REGIMES
from wide_transfer.transport_learner import CheckedTrials


QUALIFIED = tuple(family for family, spec in FAMILIES.items() if spec.qualified)
WITNESS_DRAWS = range(1054300, 1054364)


class SeaquestWitness:
    def __init__(self, task, mode, seed):
        self.task, self.mode = task, mode
        self.random = Random(seed)

    def steer(self, task):
        native = task.native
        if self.mode == "objective":
            if native.diver_count > 0:
                return 2
            targets = native.divers
        else:
            targets = [*native.e_fish, *native.e_subs]
        if not targets:
            return 4 if native.sub_y < 3 else 2 if native.sub_y > 3 else 5
        x, y, *_ = min(targets, key=lambda t: abs(t[0] - native.sub_x) + abs(t[1] - native.sub_y))
        if native.sub_y != y:
            return 4 if native.sub_y < y else 2
        if self.mode == "objective" or (native.sub_x < x) != native.sub_or:
            return 3 if native.sub_x < x else 1
        return 5

    def encoded(self, command):
        return (command - 2) % len(self.task.actions) if self.mode == "actions" else command

    def evaluate(self, command, seed):
        forecast = self.task.forecast(seed)
        for step in range(8):
            action = command if step == 0 else self.encoded(self.steer(forecast))
            payout, done = forecast.advance(action, self.mode, True)
            if done:
                return (2 if payout > forecast.floor else 0, 0.0)
        native = forecast.native
        if self.mode == "objective":
            if native.diver_count > 0:
                progress = 16 - native.sub_y
            else:
                distance = min((abs(x[0] - native.sub_x) + abs(x[1] - native.sub_y) for x in native.divers), default=10)
                progress = -distance
        else:
            enemies = [*native.e_fish, *native.e_subs]
            approach = min((abs(x[1] - native.sub_y) + ((x[0] > native.sub_x) != native.sub_or)
                            for x in enemies), default=abs(native.sub_y - 3))
            progress = forecast.points / SEAQUEST_POINTS - .08 * approach
        return 1, float(progress)

    def action(self):
        seed = self.random.getrandbits(32)
        preferred = self.encoded(self.steer(self.task))
        return max(self.task.actions, key=lambda action: (*self.evaluate(action, seed), action == preferred))


def witness_trial(family, mode, draw):
    environment = NativeEpisodes(family, mode, 0, f"checked-command-native-witness:{draw}")
    try:
        world = CheckedTrials(environment)
        world.reset()
        task = environment.task
        expected = None
        if family == "open_spiel_nim":
            expected, _ = nim_oracle(task.initial, 0, mode == "objective", mode == "dynamics")
        elif family == "seaquest":
            controller = SeaquestWitness(task, mode, f"seaquest-witness:{draw}")
        else:
            controller = LqrWitness(task, mode)

        for _ in range(environment.interface.horizon - 1):
            if family == "open_spiel_nim":
                _, command = nim_oracle(task.piles, 0, mode == "objective", mode == "dynamics")
                if mode == "actions":
                    command = (command - 3) % len(task.actions)
            else:
                command = controller.action()
            _, outcome = world.step(command)
            if outcome.done:
                break
        if not outcome.done or environment.blocked:
            raise ValueError("the native known-mechanism controller left the registered interface or deadline")
        return dict(family=family, regime=mode, draw=draw, value=outcome.reward, steps=world.spent,
                    known_expectation=None if expected is None else task.floor + (1 - task.floor) * expected)
    finally:
        environment.close()


def study(family, mode, output):
    lock()
    rows = [witness_trial(family, mode, draw) for draw in WITNESS_DRAWS]
    floor = FAMILIES[family].baseline
    values = [row["value"] for row in rows]
    tail = .05 / (len(QUALIFIED) * len(REGIMES))
    lower = floor + (1 - floor) * lower_mean([(value - floor) / (1 - floor) for value in values], tail)
    exact = [row["known_expectation"] for row in rows if row["known_expectation"] is not None]
    cells = [dict(family=family, regime=mode, draws=len(rows), success=sum(value > floor for value in values),
                  value=mean(values), lower=lower, upper=1.0, steps=mean(row["steps"] for row in rows),
                  known_expectation=mean(exact) if exact else None)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=QUALIFIED, required=True)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.regime, args.output)
