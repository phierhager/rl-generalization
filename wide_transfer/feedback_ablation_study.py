"""Compare released feedback with fixed replays of its own action programs."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.inventory_panel import FAMILY as INVENTORY, InventoryEpisodes
from wide_transfer.inventory_study import lock
from wide_transfer.panel import REGIMES
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningFit, restore
from wide_transfer.replanning_panel import ReplanningEpisodes
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.stochastic_decisions import run
from wide_transfer.top_spin_support_ablation import checkpoint


WORLDS = {INVENTORY: InventoryEpisodes, "hungarian_rings": ReplanningEpisodes, "continuous_lander": ReplanningEpisodes}
DRAWS = range(999000, 999008)
SHARDS = 2
DEMONSTRATIONS = 8
SCREEN_RESETS = 4
TEST_RESETS = 32


def trial(make, family, mode, seed, policy):
    world = make(family, mode, 0, seed)
    try:
        horizon = world.interface.horizon
        rolled = episode(world, horizon + 1, policy(world))
        actions = tuple(action for _, action, _ in rolled.trace if action != world.interface.fallback)
        return rolled.returned, actions
    finally:
        world.close()


def schedule(commands):
    def make(world):
        interface = world.interface
        return DeadlineController(ContextPulse(commands, interface.horizon, interface.fallback))
    return make


def certify(make, family, mode, seed, controller):
    world = make(family, mode, 0, seed)
    try:
        return checked(world, controller(world))
    finally:
        world.close()


def case(family, draw, mode):
    make = WORLDS[family]
    seed = f"feedback-ablation:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    training = make(family, mode, switch, f"training:{seed}")
    try:
        fit = partial(ReplanningFit, previous={}, archives={})
        learned = run(training, f"learner:{seed}", TOTAL, fit_factory=fit)
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("the ablation draw violated the sealed interaction budget")
        floor = training.interface.fixed_retreat
        key, _ = checkpoint(learned, mode, switch)
        record = learned["records"].get(key)
    finally:
        training.close()
    row = dict(family=family, mode=mode, draw=draw, checkpoint_release=record is not None,
               demonstrations=0, distinct_programs=0, feedback_approved=False, schedule_approved=False,
               feedback_value=floor, schedule_value=floor, bank_hindsight=floor,
               feedback_released=floor, schedule_released=floor)
    if record is None:
        return row

    def feedback(world):
        return restore(record, world.interface.horizon)

    traced = [trial(make, family, mode, f"demonstration:{seed}:{index}", feedback) for index in range(DEMONSTRATIONS)]
    programs = tuple(dict.fromkeys(actions for value, actions in traced if value > floor and actions))
    if not programs:
        programs = ((),)
    bank = tuple(schedule(program) for program in programs)

    def scores(controller, stage, count):
        return tuple(trial(make, family, mode, f"{stage}:{seed}:{reset}", controller)[0] for reset in range(count))

    screening = tuple(scores(program, "screen", SCREEN_RESETS) for program in bank)
    selected = max(range(len(bank)), key=lambda index: (mean(screening[index]), -len(programs[index])))
    fixed = bank[selected]
    test = tuple(scores(program, "test", TEST_RESETS) for program in bank)
    fixed_value = mean(test[selected])
    best_possible = mean(max(returns) for returns in zip(*test, strict=True))
    return_feedback = mean(scores(feedback, "test", TEST_RESETS))
    feedback_approved = certify(make, family, mode, f"checking:{seed}", feedback)
    schedule_approved = certify(make, family, mode, f"checking:{seed}", fixed)
    return dict(row, demonstrations=sum(value > floor for value, _ in traced), distinct_programs=sum(bool(p) for p in programs),
                feedback_approved=feedback_approved, schedule_approved=schedule_approved, feedback_value=return_feedback,
                schedule_value=fixed_value, bank_hindsight=best_possible,
                feedback_released=return_feedback if feedback_approved else floor, schedule_released=fixed_value if schedule_approved else floor)


def study(family, shard, output):
    lock()
    rows = [case(family, draw, mode) for draw in DRAWS[shard::SHARDS] for mode in REGIMES]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        group = [row for row in rows if row["mode"] == mode]
        cells.append(dict(family=family, mode=mode, draws=len(group),
                          **{field: sum(row[field] for row in group) for field in
                             ("checkpoint_release", "feedback_approved", "schedule_approved")},
                          **{field: mean(row[field] for row in group) for field in
                             ("demonstrations", "distinct_programs", "feedback_value", "schedule_value", "bank_hindsight",
                              "feedback_released", "schedule_released")}))
    write_csv(output / "feedback-ablation.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
