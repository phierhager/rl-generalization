"""Compare novelty with reproducibility when allocating protected exploration."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.coherent_program_development import schedules
from wide_transfer.continuation_development import scales
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.program_bank_development import WORLDS, checked
from wide_transfer.spatial_fit import ContextPulse


ARMS = ("fixed_programs", "mean_novelty", "repeatable_novelty")
DRAWS = range(900200, 900208)
SHARDS = 2
INITIAL_PROGRAMS = 8
REPEATS = 2
RESETS = 32


@dataclass(frozen=True)
class WitnessedProgram:
    commands: tuple
    responses: np.ndarray
    successes: int
    steps: int


def mutate(commands, rng):
    """Repeat one witnessed block at a new phase while keeping the command law fixed."""
    length = min(len(commands) // 2, rng.choice((4, 8, 16, 32)))
    start = rng.randrange(len(commands) - length + 1)
    target = rng.randrange(len(commands) - length + 1)
    return (*commands[:target], *commands[start:start + length], *commands[target + length:])


def novelty(witnesses, scale, repeatable):
    responses = np.asarray([entry.responses / scale for entry in witnesses])
    responses = responses.reshape(len(witnesses), REPEATS, -1)
    if repeatable:
        differences = responses[:, None, :, None, :] - responses[None, :, None, :, :]
        separation = np.square(differences).sum(axis=-1).min(axis=(2, 3))
    else:
        centers = responses.mean(axis=1)
        separation = np.square(centers[:, None, :] - centers[None, :, :]).sum(axis=-1)
    np.fill_diagonal(separation, np.inf)
    distance = np.sqrt(separation.min(axis=1))
    if repeatable:
        disagreement = np.linalg.norm(responses[:, 0] - responses[:, 1], axis=1)
        distance = np.maximum(0, distance - disagreement)
    return distance


def parent(witnesses, scale, arm, index):
    scores = novelty(witnesses, scale, arm == "repeatable_novelty")
    if index % 3 == 0:
        selected = max(range(len(witnesses)), key=lambda i: (witnesses[i].successes, scores[i]))
    else:
        selected = int(scores.argmax())
    return witnesses[selected].commands


def explore(world, seed, arm):
    interface = world.interface
    rng = Random(f"program-mutation:{seed}")
    witnesses, scale, first_reward = [], None, None
    count = BUDGET.fit // (REPEATS * (interface.horizon + 1))
    if count <= INITIAL_PROGRAMS:
        raise ValueError("the fit budget does not leave any adaptive exploration")
    targets = np.asarray((0.25, 0.5, 0.75, 1.0)) * (interface.horizon - 1)
    for index, (base, _) in enumerate(schedules(interface, seed)):
        if index >= count:
            break
        commands = tuple(map(int, base))
        if index >= INITIAL_PROGRAMS and index % 2 == 0 and arm != "fixed_programs":
            commands = mutate(parent(witnesses, scale, arm, index), rng)
        states, successes, steps = [], 0, 0
        for _ in range(REPEATS):
            policy = DeadlineController(ContextPulse(commands, interface.horizon, interface.fallback))
            trial = episode(world, BUDGET.fit, policy)
            observations = np.asarray(world.logs[trial.start])
            positions = np.minimum(targets.astype(int), len(observations) - 1)
            states.append(observations[positions] - observations[0])
            if trial.returned > interface.fixed_retreat:
                successes += 1
                if first_reward is None:
                    first_reward = world.spent
            steps += len(trial.trace)
        witnesses.append(WitnessedProgram(commands, np.asarray(states), successes, steps))
        if index + 1 == INITIAL_PROGRAMS:
            scale = scales(np.vstack([entry.responses.reshape(-1, entry.responses.shape[-1]) for entry in witnesses]))
    if len(witnesses) != count or world.spent > BUDGET.fit:
        raise ValueError("exploration violated the shared program count or interaction budget")
    return witnesses, first_reward


def case(family, draw, arm):
    make = WORLDS[family]
    seed = f"repeatable-exploration:{family}:{draw}"
    fit = make(family, f"fitting:{seed}", capture=True)
    try:
        floor, horizon, fallback = fit.interface.fixed_retreat, fit.interface.horizon, fit.interface.fallback
        witnesses, first_reward = explore(fit, seed, arm)
        fit_steps = fit.spent
    finally:
        fit.close()
    positives = [entry for entry in witnesses if entry.successes]
    ranked = sorted(positives, key=lambda entry: (-entry.successes, entry.steps))
    shortlist = list(dict.fromkeys(entry.commands for entry in ranked))[:4]
    row = dict(family=family, draw=draw, arm=arm, fit_steps=fit_steps, programs=len(witnesses), first_reward=first_reward,
               reward_programs=len(positives), repeated_successes=sum(entry.successes == REPEATS for entry in positives),
               approved=False, value=floor, released=floor)
    if not shortlist:
        return row
    bank = {index: DeadlineController(ContextPulse(commands, horizon, fallback)) for index, commands in enumerate(shortlist)}
    screening = make(family, f"screening:{seed}")
    try:
        selected, _ = select(screening, bank, BUDGET.screen)
        candidate = bank[selected]
    finally:
        screening.close()
    audit = make(family, f"checking:{seed}")
    try:
        approved = checked(audit, candidate)
    finally:
        audit.close()
    evaluation = make(family, f"evaluation:{seed}")
    try:
        value = mean(episode(evaluation, evaluation.spent + horizon + 1, candidate).returned for _ in range(RESETS))
    finally:
        evaluation.close()
    return dict(row, approved=approved, value=value, released=value if approved else floor)


def develop(family, shard, output):
    rows = [case(family, draw, arm) for draw in DRAWS[shard::SHARDS] for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=family, arm=arm, draws=len(group),
                          discoveries=sum(row["first_reward"] is not None for row in group),
                          approved=sum(row["approved"] for row in group),
                          **{key: mean(row[key] for row in group) for key in
                             ("fit_steps", "programs", "reward_programs", "repeated_successes", "value", "released")}))
    write_csv(output / "repeatable-exploration.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
