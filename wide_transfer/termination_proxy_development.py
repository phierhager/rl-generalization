"""Test whether early termination can steer protected exploration before reward is found."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.coherent_program_development import schedules
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.lander_controller_witness import FAMILY as LANDER
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.replanning_panel import ReplanningEpisodes
from wide_transfer.return_feedback_development import REGIMES, WORLDS as DISCLOSED
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


WORLDS = {**DISCLOSED, LANDER: ReplanningEpisodes}
ARMS = ("ordinary", "reward_only", "reward_then_duration")
DRAWS = range(900520, 900526)
SHARDS = 3
RESETS = 32
COMMON_FIT = BUDGET.fit // 2
SEED_PROGRAMS = 4


def parent(history, use_duration):
    def key(estimates):
        priority = sum(gain for gain, _ in estimates) / (len(estimates) + 2)
        failed = [duration for gain, duration in estimates if gain == 0]
        duration = mean(failed) if use_duration and priority == 0 and failed else 0
        return priority, duration

    return max(history, key=lambda program: key(history[program]))


def mutate(program, available, rng):
    length = min(len(program), rng.choice((2, 4, 8, 16, 32)))
    start = rng.randrange(len(program) - length + 1)
    old = program[start:start + length]
    replacement = tuple(rng.choice(available) for _ in old)
    if replacement == old:
        replacement = (rng.choice(tuple(action for action in available if action != old[0])), *old[1:])
    return (*program[:start], *replacement, *program[start + length:])


def probe(world, fit, seed, arm):
    interface = world.interface
    horizon, fallback, floor = interface.horizon, interface.fallback, interface.fixed_retreat
    available = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
    opportunities = (BUDGET.fit - world.spent) // (horizon + 1)
    if len(available) < 2 or opportunities < SEED_PROGRAMS:
        raise ValueError("the comparison requires two protected commands and four full probe opportunities")
    rng = Random(f"duration-mutations:{seed}")
    history, failures = defaultdict(list), []
    adaptive, positive, matched = 0, 0, []
    for index, (program, _) in enumerate(schedules(interface, f"duration-sequence:{seed}")):
        if index >= opportunities:
            break
        program = tuple(map(int, program))
        if index >= SEED_PROGRAMS and index % 2 == 0:
            source = parent(history, arm == "reward_then_duration")
            program = mutate(source, available, rng)
            adaptive += 1
        policy = DeadlineController(ContextPulse(program, horizon, fallback))
        trial = episode(world, BUDGET.fit, policy)
        learn_trial(fit, trial, fallback)
        gain = trial.returned - floor
        duration = sum(action != fallback for _, action, _ in trial.trace)
        history[program].append((gain, duration))
        if index < SEED_PROGRAMS:
            matched.append(trial)
        if gain > 0:
            positive += 1
        else:
            failures.append(duration)
    if sum(map(len, history.values())) != opportunities:
        raise ValueError("the matched exploration budget did not cover all probe opportunities")
    return dict(programs=opportunities, mutations=adaptive, rewarded_programs=positive,
                matched_probe_hash=probe_digest(matched), failures=len(failures),
                distinct_failure_lengths=len(set(failures)), failure_length=mean(failures) if failures else None)


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"termination-proxy:{family}:{draw}"
    prefix, first_probes = None, None

    def source(stage):
        return make(family, mode, 0, f"{stage}:{seed}")

    for arm in ARMS:
        environment = source("training")
        try:
            world = CheckedTrials(environment)
            interface = world.interface
            floor, horizon = interface.fixed_retreat, interface.horizon
            if not interface.can_preserve_retreat:
                raise ValueError("the protected experiment requires a valid retreat envelope")
            fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
            fit.advance(world, COMMON_FIT, COMMON_FIT)
            digest = probe_digest(fit.trials)
            prefix = prefix or digest
            if digest != prefix:
                raise ValueError("the experimental arms received different common experience")
            shared = len(fit.trials)
            info = (dict(programs=0, mutations=0, rewarded_programs=0, matched_probe_hash=None,
                         failures=0, distinct_failure_lengths=0, failure_length=None)
                    if arm == "ordinary" else probe(world, fit, seed, arm))
            digest = info["matched_probe_hash"]
            if digest is not None:
                first_probes = first_probes or digest
                if first_probes != digest:
                    raise ValueError("the two program arms must start with the same probe traces")
            fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
            bank = build_bank(fit)
            if environment.blocked or world.spent != BUDGET.fit:
                raise ValueError("the protected fit failed the shared charged interaction limit")
        finally:
            environment.close()

        screen = source("screening")
        try:
            chosen, _ = select(CheckedTrials(screen), bank, BUDGET.screen)
        finally:
            screen.close()
        audit = source("audit")
        try:
            approved = checked(audit, bank[chosen])
        finally:
            audit.close()
        assessment = source("assessment")
        try:
            world = CheckedTrials(assessment)
            value = mean(episode(world, world.spent + horizon + 1, bank[chosen]).returned for _ in range(RESETS))
        finally:
            assessment.close()
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=prefix, selected=chosen, approved=approved,
                   initial_rewards=sum(trial.returned > floor for trial in fit.trials[:shared]),
                   later_rewards=sum(trial.returned > floor for trial in fit.trials[shared:]),
                   value=value, released=value if approved else floor, **info)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    totals = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            failed = [row["failure_length"] for row in group if row["failure_length"] is not None]
            totals.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                               approved=sum(row["approved"] for row in group),
                               failure_length=mean(failed) if failed else None,
                               **{field: mean(row[field] for row in group) for field in
                                  ("programs", "mutations", "rewarded_programs", "failures", "distinct_failure_lengths",
                                   "initial_rewards", "later_rewards", "value", "released")}))
    write_csv(output / "termination-proxy.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
