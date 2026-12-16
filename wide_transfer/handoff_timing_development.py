"""Measure when a native teacher can still recover a public-feedback rollout."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continuation_regret_development import resume, trajectory
from wide_transfer.feedback_distillation_development import (LABELS, REGIMES, RINGS, WORLDS, NearestFeedback,
                                                               sample, teacher)
from wide_transfer.public_readout_development import expose_public
from wide_transfer.verify_replanning import verify_replanning


DRAWS = range(900620, 900626)
SHARDS = 3
CALIBRATION = 32
RESETS = 16
BLOCKS = 8


class MeasuredFeedback:
    def __init__(self, policy):
        self.policy, self.distances = policy, []

    def action(self, context, remaining):
        vector = self.policy.readouts((context[0],), (context[1],))[0] / self.policy.scale
        distance, _ = self.policy.tree.query(vector)
        self.distances.append(float(distance))
        return self.policy.action(context, remaining)


def first_alarm(distances, threshold):
    return next((time for time, distance in enumerate(distances) if distance > threshold), None)


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"handoff-timing:{family}:{draw}"

    def source(stage):
        environment = make(family, mode, 0, f"{stage}:{seed}")
        return environment if family == RINGS else expose_public(environment)

    training = source("training")
    try:
        data, interactions, _ = sample(training, teacher(training, family, mode), "training", 2 * LABELS)
        policy = NearestFeedback(data, training.interface.fallback, history=True)
    finally:
        training.close()

    def observe(stage, driver):
        environment = source(stage)
        measured = MeasuredFeedback(policy)
        try:
            actions, value = trajectory(environment, teacher(environment, family, mode), measured, driver)
            return actions, value, measured.distances
        finally:
            environment.close()

    # Calibrate episode maxima so that many decisions within one episode do not inflate false alarms.
    threshold = max(max(observe(f"calibration-{reset}", "teacher")[2]) for reset in range(CALIBRATION))
    traces = [observe(f"scoring-{reset}", "student") for reset in range(RESETS)]
    stops = [first_alarm(distances, threshold) for _, _, distances in traces]
    clock = stops.copy()
    Random(f"clock-control:{seed}").shuffle(clock)
    for reset, (actions, student_value, _) in enumerate(traces):
        stage = f"scoring-{reset}"
        native_trace, teacher_value, teacher_distances = observe(stage, "teacher")
        profile = {len(actions): student_value, 0: teacher_value}

        def handoff(when):
            if when is None or when >= len(actions):
                return student_value
            if when not in profile:
                environment = source(stage)
                try:
                    expert = teacher(environment, family, mode)
                    profile[when] = resume(environment, expert, actions, when, actions[when].expert)
                finally:
                    environment.close()
            return profile[when]

        checkpoints = [step * len(actions) // BLOCKS for step in range(BLOCKS + 1)]
        returns = [handoff(when) for when in checkpoints]
        support_stop, clock_stop = stops[reset], clock[reset]
        support_value, clock_value = handoff(support_stop), handoff(clock_stop)
        missed = next((step for step, value in enumerate(returns) if value < teacher_value), None)
        yield dict(family=family, regime=mode, draw=draw, reset=reset, train_spent=interactions, threshold=threshold,
                   student_length=len(actions), teacher_length=len(native_trace), teacher_alarm=first_alarm(teacher_distances, threshold),
                   support_stop=support_stop, clock_stop=clock_stop, clock_executed=clock_stop is not None and clock_stop < len(actions),
                   first_loss_block=missed, recovered_later=missed is not None and any(value >= teacher_value for value in returns[missed + 1:]),
                   student=student_value, teacher=teacher_value, support_handoff=support_value, clock_handoff=clock_value,
                   **{f"block_{step}": value for step, value in enumerate(returns)})


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        group = [row for row in rows if row["regime"] == mode]
        cells.append(dict(family=family, regime=mode, draws=len({r["draw"] for r in group}), resets=len(group),
                          teacher_alarms=sum(r["teacher_alarm"] is not None for r in group),
                          support_stops=sum(r["support_stop"] is not None for r in group),
                          clock_stops=sum(r["clock_executed"] for r in group),
                          recovered_later=sum(r["recovered_later"] for r in group),
                          **{field: mean(row[field] for row in group) for field in
                             ("student", "teacher", "support_handoff", "clock_handoff", *(f"block_{i}" for i in range(BLOCKS + 1)))}))
    write_csv(output / "handoff-timing.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
