"""Reuse factual executions when several candidate policies agree on the actions."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import signature
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.local_replan_development import WORLDS
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningFit, restore
from wide_transfer.stochastic_decisions import run
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("round_robin", "uniform_direct", "trajectory_reuse")
REGIMES = ("stationary", "dynamics", "objective")
DRAWS = range(900260, 900266)
SHARDS = 3
RESETS = 32


def follows(policy, trial):
    context = policy.representation.start(trial.observation)
    alarm = False
    for remaining, actual, outcome in trial.trace:
        proposed = policy.action(context, remaining, alarm)
        if proposed != actual:
            return False
        expected = policy.guards.get((context, actual))
        alarm = alarm or (expected is not None and expected != signature(outcome))
        context = policy.representation.advance(context, actual, outcome.observation)
    return True


def collect(make, family, mode, seed, records, choices):
    for index, selected in enumerate(choices):
        world = make(family, mode, 0, f"screening:{seed}:{index}")
        try:
            horizon = world.interface.horizon
            observed = episode(world, horizon + 1, restore(records[selected], horizon))
        finally:
            world.close()
        yield observed, horizon


def screen(records, traces, choices, floor, reuse):
    scores, counts = [0.0] * len(records), [0] * len(records)
    for (trial, horizon), action in zip(traces, choices, strict=True):
        gain = (trial.returned - floor) / (1 - floor)
        if reuse:
            matching = [index for index, record in enumerate(records) if follows(restore(record, horizon), trial)]
            if action not in matching:
                raise ValueError("the replay did not match the controller that emitted the logged trajectory")
            weight = len(records) / len(matching)
            for index in matching:
                scores[index] += weight * gain
                counts[index] += 1
        else:
            scores[action] += gain
            counts[action] += 1
    if reuse:
        estimates = [score / len(traces) for score in scores]
    else:
        estimates = [score / count if count else -1.0 for score, count in zip(scores, counts, strict=True)]
    selection = max(range(len(records)), key=estimates.__getitem__)
    return selection, estimates[selection], counts[selection], sum(counts)


def assess(make, family, mode, seed, record):
    checking = make(family, mode, 0, f"checking:{seed}")
    try:
        approved = checked(checking, restore(record, checking.interface.horizon))
    finally:
        checking.close()
    returns = []
    for reset in range(RESETS):
        world = make(family, mode, 0, f"evaluation:{seed}:{reset}")
        try:
            horizon = world.interface.horizon
            returns.append(episode(world, horizon + 1, restore(record, horizon)).returned)
        finally:
            world.close()
    return mean(returns), approved


def case(family, draw, mode):
    make = WORLDS[family]
    seed = f"trajectory-screen:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    training = make(family, mode, switch, f"training:{seed}")
    try:
        fit = partial(ReplanningFit, previous={}, archives={})
        learned = run(training, f"learner:{seed}", TOTAL, fit_factory=fit)
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("the source learner violated its charged budget")
        floor, horizon = training.interface.fixed_retreat, training.interface.horizon
    finally:
        training.close()
    start, end = (0, BUDGET.initial) if mode == "stationary" else (switch, switch + RECOVERY)
    preparation = next((cycle for cycle in learned["cycles"] if start <= cycle["start"] <= cycle["finish"] <= end
                        and cycle.get("screen")), None)
    if preparation is None:
        for arm in ARMS:
            yield dict(family=family, regime=mode, draw=draw, arm=arm, offered=0, unique=0, selected=None,
                       screen_episodes=0, screen_interactions=0, selected_matches=0, total_matches=0, estimate=0.0, value=floor,
                       released=floor, approved=False)
        return

    keys = tuple(preparation["screen"])
    identities = tuple(preparation["bank"][name] for name in keys)
    records = tuple(learned["records"][key] for key in identities)
    count = BUDGET.screen // (horizon + 1)
    rng = Random(f"uniform-logger:{seed}")
    rotating = tuple(index % len(records) for index in range(count))
    uniform = tuple(rng.randrange(len(records)) for _ in range(count))
    scheduled = tuple(collect(make, family, mode, seed, records, rotating))
    logged = tuple(collect(make, family, mode, seed, records, uniform))
    screens = ((scheduled, rotating, False), (logged, uniform, False), (logged, uniform, True))
    verified = {}
    for arm, (traces, choices, reuse) in zip(ARMS, screens, strict=True):
        selection, estimated, matches, all_matches = screen(records, traces, choices, floor, reuse)
        if selection not in verified:
            verified[selection] = assess(make, family, mode, seed, records[selection])
        value, approved = verified[selection]
        yield dict(family=family, regime=mode, draw=draw, arm=arm, offered=len(records), unique=len(set(identities)),
                   selected=keys[selection], screen_episodes=count,
                   screen_interactions=sum(1 + len(trial.trace) for trial, _ in traces), selected_matches=matches, total_matches=all_matches,
                   estimate=estimated, value=value, released=value if approved else floor, approved=approved)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, draw, mode)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if row["arm"] == arm and row["regime"] == mode]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), approved=sum(row["approved"] for row in group),
                              **{field: mean(row[field] for row in group) for field in
                                 ("offered", "unique", "screen_episodes", "screen_interactions", "selected_matches",
                                  "total_matches", "estimate", "value", "released")}))
    write_csv(output / "trajectory-screen.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
