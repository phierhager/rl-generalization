"""Test whether protected feedback reuse can generate its own training evidence."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean, median_low

from confirmatory.study import write_csv
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_study import lock
from wide_transfer.paired_decision_development import Intervention
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.success_reuse_development import WORLDS, SuccessfulReplay, demonstrations
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public, score


REGIMES = ("stationary", "observation", "actions")
ARMS = ("ordinary", "open_replay", "feedback_replay", "feedback_mutation")
DRAWS = range(1042900, 1042908)
SHARDS = 4
FIT_LIMIT = 2 * BUDGET.fit
REPLAY_RESERVE = BUDGET.fit // 2


def directed_probes(world, fit, policy, seed, kept, mutate):
    interface = world.interface
    horizon, fallback = interface.horizon, interface.fallback
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
    lengths = [sum(action != fallback for _, action, _ in trial.trace) for trial in kept]
    last_change = max(1, min(median_low(lengths), horizon - 1))
    end = world.spent + REPLAY_RESERVE
    rng = Random(f"followup:{seed}")
    attempts = gains = changes = 0
    while world.spent + horizon + 1 <= end:
        if mutate and attempts % 2 == 0:
            command = rng.choice(actions)
            varied = Intervention(policy, horizon, rng.randrange(last_change), lambda _: command)
        else:
            varied = None
        trial = episode(world, end, DeadlineController(varied if varied is not None else policy))
        learn_trial(fit, trial, fallback)
        attempts += 1
        gains += trial.returned > interface.fixed_retreat
        changes += varied is not None and varied.decision is not None and varied.command != varied.decision[2]
    return attempts, gains, changes


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"feedback-bootstrap:{family}:{draw}"
    common = None
    for arm in ARMS:
        source = public(make, family, mode, f"training:{seed}")
        try:
            world = CheckedTrials(source)
            interface = world.interface
            floor = interface.fixed_retreat
            fit = MarkerMemoryFit(interface, f"learner:{seed}", floor, previous={}, archives={})
            fit.advance(world, BUDGET.fit, BUDGET.fit)
            initial = len(fit.trials)
            digest = probe_digest(fit.trials)
            if common is not None and common != digest:
                raise ValueError("arms started from different protected observations")
            common = digest
            kept, _, discoveries = demonstrations(fit.trials, floor, interface.fallback, fit.seed)
            fit.bank()
            policy = fit.marker_feedback if fit.marker_feedback is not None else fit.memory
            usable = policy is not None and bool(kept)
            attempts = gains = changes = spent = 0
            if usable and arm != "ordinary":
                if arm == "open_replay":
                    policy = SuccessfulReplay(kept, interface)
                attempts, gains, changes = directed_probes(world, fit, policy, seed, kept, arm == "feedback_mutation")
                spent = world.spent - BUDGET.fit
            fit.advance(world, FIT_LIMIT, FIT_LIMIT - world.spent)
            added = sum(trial.returned > floor for trial in fit.trials[initial:])
            total_new = len(fit.trials) - initial
            bank = build_bank(fit)
            if source.blocked or world.spent != FIT_LIMIT or not 0 <= spent <= REPLAY_RESERVE:
                raise ValueError("feedback reuse exceeded its protected budget")
        finally:
            source.close()

        screen = public(make, family, mode, f"screen:{seed}")
        try:
            choice, _ = select(CheckedTrials(screen), bank, BUDGET.screen)
        finally:
            screen.close()
        value, approved = score(make, family, mode, seed, bank[choice])
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=digest, initial_gains=discoveries,
                   usable=usable, replay_interactions=spent, replay_trials=attempts, replay_gains=gains,
                   interventions=changes, new_trials=total_new, new_gains=added, choice=choice,
                   memory_selected=choice in ("success_memory", "marker_feedback"), value=value,
                   approved=approved, released=value if approved else floor)


def study(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              **{field: sum(row[field] for row in group) for field in
                                 ("usable", "memory_selected", "approved")},
                              **{field: mean(row[field] for row in group) for field in
                                 ("initial_gains", "replay_interactions", "replay_trials", "replay_gains", "interventions",
                                  "new_trials", "new_gains", "value", "released")}))
    write_csv(output / "feedback-bootstrap.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
