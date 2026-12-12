"""Learn local numerical feedback from measured small-response commands."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.action_geometry_development import ridge
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_feedback_development import EFFORT_WEIGHTS, REGIMES, LearnedDynamics
from wide_transfer.equilibrium_feedback_loop import RecordedEquilibrium
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.stabilizable_feedback_development import WORLDS, allow_unstable
from wide_transfer.structured_decisions import build_bank
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("ordinary", "all_commands", "matched_count", "small_response")
DRAWS = range(1057300, 1057308)
SMOKE = 1057360
SHARDS = 4
DOSAGE_ROUNDS = 16
PULSE = 6
FLAGS = ("checked", "feedback_selected", "approved", "paid_loss")
VALUES = ("command_count", "local_rank_agreement", "balance_trials", "released", "value", "feedback_bank_value")


def measure(world, actions, limit, rng):
    interface = world.interface
    horizon, fallback = interface.horizon, interface.fallback
    groups = [[], []]
    for block in range(DOSAGE_ROUNDS):
        commands = list(actions)
        rng.shuffle(commands)
        for command in commands:
            trial = episode(world, limit, ContextPulse((command,), horizon, fallback))
            _, executed, outcome = trial.trace[0]
            if executed == command and isinstance(trial.observation, PublicVector) and isinstance(outcome.observation, PublicVector):
                groups[block % 2].append((trial.observation.public, command, outcome.observation.public))
    width = len(groups[0][0][0]) // 2 if groups[0] else 0
    if not width or not all(groups):
        return tuple(actions), 0
    starts = np.asarray([obs[:width] for records in groups for obs, _, _ in records])
    low, center, high = np.quantile(starts, (.1, .5, .9), axis=0)
    scale = np.maximum(high - low, .025)
    count = max(2, len(actions) // 2)
    low_effects = []
    for records in groups:
        before, commands, after = (np.asarray(col) for col in zip(*records, strict=True))
        labels = commands[:, None] == actions
        if np.min(labels.sum(axis=0)) < 3:
            return tuple(actions), 0
        design = np.column_stack(((before[:, :width] - center) / scale, labels))
        offsets = ridge(design, (after[:, :width] - before[:, :width]) / scale, .10)[-len(actions):]
        response = np.linalg.norm(offsets - np.median(offsets, axis=0), axis=1)
        low_effects.append(set(np.argsort(response, kind="stable")[:count]))
    intersection = low_effects[0] & low_effects[1]
    agreement = len(intersection) / count
    return (tuple(actions[i] for i in sorted(intersection)) if agreement >= .75 else tuple(actions)), agreement


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"local-actuation:{family}:{draw}"
    setup = expose_public(make(family, mode, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(setup)
        interface = world.interface
        floor, fallback, horizon = interface.fixed_retreat, interface.fallback, interface.horizon
        fit = ReplanningFit(interface, seed, floor, previous={}, archives={})
        fit.advance(world, BUDGET.fit // 2, BUDGET.fit // 2)
        baseline = build_bank(fit)
    finally:
        setup.close()
    actions = tuple(sorted((set(interface.deployment) & set(interface.protected)) - {fallback}))
    if len(actions) < 4 or horizon < 3 or len(actions) * DOSAGE_ROUNDS * 3 >= BUDGET.fit // 2:
        raise ValueError("this development comparison requires a numerical command catalogue with protected pulses")

    # The probe comparisons share the simulator seed and initial action measurements.
    common = None

    def independent(candidate, stage, resets):
        assessment = expose_public(make(family, mode, 0, f"{stage}:{seed}"))
        try:
            checked = CheckedTrials(assessment)
            cap = horizon + 1
            values = [episode(checked, checked.spent + cap, candidate).returned for _ in range(resets)]
            if assessment.blocked or min(values) < floor:
                raise ValueError("a frozen feedback proposal left the independent assessment interface")
            return mean(values)
        finally:
            assessment.close()

    for arm in ARMS:
        training = expose_public(make(family, mode, 0, f"identification:{seed}"))
        try:
            world = CheckedTrials(training)
            small, agreement = measure(world, actions, BUDGET.fit // 2, Random(f"command-response:{seed}"))
            snapshot = small, agreement, world.spent
            if common is None:
                common = snapshot
            if snapshot != common:
                raise ValueError("the action dose comparison changed the shared response evidence")
            selected_commands = actions
            if arm == "small_response":
                selected_commands = small
            elif arm == "matched_count":
                selected_commands = tuple(sorted(Random(f"matched-count:{seed}").sample(actions, len(small))))
            probes = []
            explore = Random(f"near-reset-controls:{seed}")
            if arm != "ordinary":
                length = min(horizon - 1, PULSE)
                while world.spent + length + 2 <= BUDGET.fit // 2:
                    chosen = tuple(explore.choices(selected_commands, k=length))
                    probes.append(episode(world, BUDGET.fit // 2, ContextPulse(chosen, horizon, fallback)))
            if training.blocked:
                raise ValueError("the local response experiment requested an invalid command")
        finally:
            training.close()

        model = allow_unstable(LearnedDynamics(probes, selected_commands)) if probes else None
        bank = dict(baseline)
        options = set()
        for index, effort in enumerate(EFFORT_WEIGHTS):
            key = f"local_actuation_{index}"
            bank[key] = baseline["compact"]
            if model is not None:
                try:
                    policy = RecordedEquilibrium(model, horizon, fallback, effort, horizon)
                except np.linalg.LinAlgError:
                    continue
                if np.isfinite(policy.costs).all():
                    bank[key] = DeadlineController(policy)
                    options.add(key)
        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
            if screening.blocked:
                raise ValueError("a screened local proposal used an invalid command")
        finally:
            screening.close()
        value, _, approved, trials = assess(make, family, mode, seed, bank[selected])
        nominated = max(sorted(options), key=lambda name: independent(bank[name], "bank-rank", 8), default=None)
        bank_value = independent(bank[nominated], "bank-validation", 16) if nominated is not None else floor
        yield dict(family=family, regime=mode, draw=draw, arm=arm, command_count=len(selected_commands),
                   local_rank_agreement=agreement, balance_trials=len(probes), checked=bool(options), feedback_selected=selected in options,
                   approved=approved, value=value, released=value if approved else floor,
                   feedback_bank_value=bank_value,
                   paid_loss=any(trial.returned < floor for trial in trials))


def study(family, shard, output, smoke):
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    modes = ("stationary",) if smoke else REGIMES
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        subset = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(subset),
                          **{f: sum(r[f] for r in subset) for f in FLAGS},
                          **{f: mean(r[f] for r in subset) for f in VALUES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "local-actuation.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
