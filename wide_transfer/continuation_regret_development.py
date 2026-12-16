"""Measure the outcome consequences of individual action disagreements on matched histories."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.feedback_distillation_development import (LABELS, REGIMES, RINGS, WORLDS, NearestFeedback,
                                                               TwoReadouts, sample, teacher)
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


PREFIXES = ("teacher", "student")
DRAWS = range(900600, 900606)
SHARDS = 3
RESETS = 8
BRANCHES = 4


@dataclass(frozen=True)
class Decision:
    observation: int
    expert: int
    student: int
    executed: int
    successor: int
    reward: float
    done: bool


def trajectory(environment, expert, student, driver):
    world = CheckedTrials(environment)
    history = TwoReadouts()
    state = history.start(world.reset())
    decisions = []
    for remaining in range(world.interface.horizon, 1, -1):
        ideal = expert()
        learned = student.action(state, remaining)
        chosen = ideal if driver == "teacher" else learned
        executed, outcome = world.step(chosen)
        decisions.append(Decision(int(state[0]), ideal, learned, executed, int(outcome.observation), outcome.reward, outcome.done))
        state = history.advance(state, executed, outcome.observation)
        if outcome.done:
            break
    else:
        _, outcome = world.step(world.interface.fallback)
    if environment.blocked or not decisions:
        raise ValueError("recorded trajectory exceeded the registered protected interface")
    world.truncate()
    return decisions, outcome.reward


def resume(environment, expert, decisions, when, forced):
    world = CheckedTrials(environment)
    horizon = world.interface.horizon
    observation = world.reset()
    for prior in decisions[:when]:
        if int(observation) != prior.observation:
            raise ValueError("same-seed branch began with a different observed prefix")
        executed, outcome = world.step(prior.executed)
        observation = outcome.observation
        if (executed, int(observation), outcome.reward, outcome.done) != (prior.executed, prior.successor, prior.reward, prior.done):
            raise ValueError("branch replay did not reproduce the original public history")
    if int(observation) != decisions[when].observation or expert() != decisions[when].expert:
        raise ValueError("branch replay changed the decision context")
    _, outcome = world.step(forced)
    for remaining in range(horizon - when - 1, 0, -1):
        if outcome.done:
            break
        _, outcome = world.step(expert() if remaining > 1 else world.interface.fallback)
    if environment.blocked or world.spent > horizon + 1:
        raise ValueError("branch evaluation exceeded the registered protected interface")
    world.truncate()
    return outcome.reward


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"continuation-consequences:{family}:{draw}"

    def source(stage):
        world = make(family, mode, 0, f"{stage}:{seed}")
        return world if family == RINGS else expose_public(world)

    training = source("fitting")
    try:
        interface = training.interface
        data, cost, _ = sample(training, teacher(training, family, mode), "fitting", LABELS * 2)
    finally:
        training.close()
    student = NearestFeedback(data, interface.fallback, history=True)
    available = tuple(sorted((set(interface.deployment) & set(interface.protected)) - {interface.fallback}))
    for driver in PREFIXES:
        original, losses, random_losses, disagreements, local_losses = [], [], [], [], []
        for reset in range(RESETS):
            stage = f"scoring-{reset}"
            environment = source(stage)
            try:
                decisions, value = trajectory(environment, teacher(environment, family, mode), student, driver)
            finally:
                environment.close()
            original.append(value)
            rng = Random(f"decision-sample:{seed}:{driver}:{reset}")
            selected = sorted(rng.sample(range(len(decisions)), k=min(BRANCHES, len(decisions))))
            effects, controls = [], []
            for when in selected:
                state = decisions[when]
                alternate = rng.choice(tuple(action for action in available if action != state.expert))
                outcomes = {}
                for action in (state.expert, state.student, alternate):
                    if action in outcomes:
                        continue
                    replay = source(stage)
                    try:
                        outcomes[action] = resume(replay, teacher(replay, family, mode), decisions, when, action)
                    finally:
                        replay.close()
                if driver == "teacher" and outcomes[state.expert] != value:
                    raise ValueError("unmodified continuation could not reproduce its reference return")
                delta = outcomes[state.expert] - outcomes[state.student]
                random_delta = outcomes[state.expert] - outcomes[alternate]
                effects.append(delta)
                controls.append(random_delta)
                disagreements.append(state.expert != state.student)
                if state.expert != state.student:
                    local_losses.append(delta)
                yield dict(kind="branch", family=family, regime=mode, draw=draw, driver=driver, reset=reset, age=when,
                           length=len(decisions), expert=state.expert, student=state.student, alternate=alternate,
                           expert_return=outcomes[state.expert], student_splice_return=outcomes[state.student],
                           random_splice_return=outcomes[alternate], student_loss=delta, random_loss=random_delta)
            losses.append(len(decisions) * mean(effects))
            random_losses.append(len(decisions) * mean(controls))
        yield dict(kind="draw", family=family, regime=mode, draw=draw, driver=driver, training_cost=cost,
                   rollouts=RESETS, comparisons=len(disagreements), mismatches=sum(disagreements),
                   disagreement_loss=mean(local_losses) if local_losses else None, value=mean(original),
                   continuation_loss=mean(losses), random_loss=mean(random_losses))


def study(family, shard, output):
    verify_replanning()
    all_rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    rows = [row for row in all_rows if row["kind"] == "draw"]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "branches.csv", [row for row in all_rows if row["kind"] == "branch"])
    cells = []
    for mode in REGIMES:
        for prefix in PREFIXES:
            group = [row for row in rows if (row["regime"], row["driver"]) == (mode, prefix)]
            disagreements = [row["disagreement_loss"] for row in group if row["disagreement_loss"] is not None]
            cells.append(dict(family=family, regime=mode, driver=prefix, draws=len(group),
                              disagreement_loss=mean(disagreements) if disagreements else None,
                              **{field: sum(row[field] for row in group) for field in ("comparisons", "mismatches")},
                              **{field: mean(row[field] for row in group) for field in
                                 ("training_cost", "value", "continuation_loss", "random_loss")}))
    write_csv(output / "continuation-regret.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
