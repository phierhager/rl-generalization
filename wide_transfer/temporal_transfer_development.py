"""Check whether successful action timing transfers across native task families."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import read_json, write_csv, write_json
from online_study.experiment import identifier
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.return_feedback_development import WORLDS
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


SOURCE_DRAWS = range(900460, 900468)
TARGET_DRAWS = range(900480, 900486)
SHARDS = 2
SOURCE_LIMIT = 24
FIT_START = BUDGET.fit // 2
RESETS = 32
ARMS = ("ordinary_probes", "transferred_timing", "shuffled_timing")


def fit_source(make, family, seed, limit):
    source = make(family, "stationary", 0, f"protected:{seed}")
    sampled = CheckedTrials(source)
    interface = sampled.interface
    if not interface.can_preserve_retreat:
        source.close()
        raise ValueError("the compare-and-transfer study needs a protected interaction floor")
    model = ReplanningFit(interface, f"learner:{seed}", interface.fixed_retreat, previous={}, archives={})
    try:
        model.advance(sampled, limit, limit)
    except Exception:
        source.close()
        raise
    return source, sampled, model


def action_pattern(trial, fallback):
    symbols = {}
    return tuple(symbols.setdefault(action, len(symbols)) for _, action, _ in trial.trace if action != fallback)


def collect(family, output):
    verify_replanning()
    patterns, counts = Counter(), Counter()
    successes = 0
    for draw in SOURCE_DRAWS:
        source, sampled, model = fit_source(WORLDS[family], family, f"timing-source:{family}:{draw}", BUDGET.fit)
        try:
            interface = sampled.interface
            unique = set()
            for trial in model.trials:
                if trial.returned <= interface.fixed_retreat:
                    continue
                successes += 1
                pattern = action_pattern(trial, interface.fallback)
                if len(set(pattern)) >= 2:
                    unique.add((interface.horizon, pattern))
                    counts[interface.horizon, pattern] += 1
            patterns.update(unique)
            if sampled.spent > BUDGET.fit or source.blocked:
                raise ValueError("timing template source exceeded its protected action budget")
        finally:
            source.close()
    shortlist = sorted(patterns, key=lambda pattern: (-patterns[pattern], -counts[pattern], len(pattern[1]), pattern))[:SOURCE_LIMIT]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"{family}.json", dict(family=family, draws=list(SOURCE_DRAWS), rewarded_episodes=successes,
               templates=[dict(horizon=horizon, sequence=list(sequence), successful_episodes=counts[horizon, sequence],
                               source_draws=patterns[horizon, sequence]) for horizon, sequence in shortlist]))


def libraries(directory, target):
    sources = []
    for family in WORLDS:
        if target == family:
            continue
        path = directory / f"{family}.json"
        library = read_json(path)
        if library["family"] != family or library["draws"] != list(SOURCE_DRAWS):
            raise ValueError(f"unexpected source library for {family}")
        if library["templates"]:
            sources.append(library)
    return sources


def target_programs(interface, sources, seed):
    available = sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback})
    count = (BUDGET.fit - FIT_START) // (interface.horizon + 1)
    if not sources:
        return ()
    pairs = []
    for index in range(count):
        origin = sources[index % len(sources)]
        rng = Random(f"commands:{seed}:{index}")
        choices = [item for item in origin["templates"] if max(item["sequence"]) < len(available)]
        if not choices:
            continue
        item = choices[(index // len(sources)) % len(choices)]
        symbols = item["sequence"]
        mapping = rng.sample(available, max(symbols) + 1)
        length = max(2, min(interface.horizon - 1, round(len(symbols) * interface.horizon / item["horizon"])))
        ordered = tuple(mapping[symbols[step * len(symbols) // length]] for step in range(length))
        if len(set(ordered)) <= 1:
            continue
        shuffled = list(ordered)
        rng.shuffle(shuffled)
        pairs.append((ordered, tuple(shuffled)))
    return tuple(pairs)


def probe_digest(trials):
    return identifier([(int(trial.observation), [(action, int(result.observation), result.reward) for _, action, result in trial.trace])
                       for trial in trials])


def case(family, draw, sources):
    seed = f"timing-target:{family}:{draw}"
    make = WORLDS[family]
    shared = None
    for arm in ARMS:
        world, protected, fit = fit_source(make, family, seed, FIT_START)
        try:
            interface = protected.interface
            floor, horizon = interface.fixed_retreat, interface.horizon
            prefix = probe_digest(fit.trials)
            shared = shared or prefix
            if prefix != shared:
                raise ValueError("the target arms disagreed on initial protected evidence")
            first = len(fit.trials)
            pairs = target_programs(interface, sources, seed)
            probes, successes = 0, 0
            if arm != "ordinary_probes":
                shuffle = arm == "shuffled_timing"
                for programs in pairs:
                    pulse = DeadlineController(ContextPulse(programs[shuffle], horizon, interface.fallback))
                    result = episode(protected, BUDGET.fit, pulse)
                    learn_trial(fit, result, interface.fallback)
                    probes += 1
                    successes += result.returned > floor
            fit.advance(protected, BUDGET.fit, BUDGET.fit - protected.spent)
            bank = build_bank(fit)
            spent = protected.spent
            if spent != BUDGET.fit or world.blocked:
                raise ValueError("target programs exceeded the common protected interaction budget")
        finally:
            world.close()
        screening = make(family, "stationary", 0, f"screening:{seed}")
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
        finally:
            screening.close()
        audit = make(family, "stationary", 0, f"audit:{seed}")
        try:
            approved = checked(audit, bank[selected])
        finally:
            audit.close()
        scoring = make(family, "stationary", 0, f"scoring:{seed}")
        try:
            checked_scoring = CheckedTrials(scoring)
            value = mean(episode(checked_scoring, checked_scoring.spent + horizon + 1, bank[selected]).returned for _ in range(RESETS))
        finally:
            scoring.close()
        yield dict(family=family, draw=draw, arm=arm, prefix=prefix, fit_spent=spent,
                   source_families=" ".join(item["family"] for item in sources), proposed_programs=len(pairs),
                   changed_orderings=sum(ordered != shuffled for ordered, shuffled in pairs),
                   tested_programs=probes, positive_programs=successes,
                   initial_rewards=sum(t.returned > floor for t in fit.trials[:first]),
                   later_rewards=sum(t.returned > floor for t in fit.trials[first:]), selected=selected,
                   value=value, approved=approved, released=value if approved else floor)


def evaluate(family, input_path, shard, output):
    verify_replanning()
    sources = libraries(input_path, family)
    rows = [row for draw in TARGET_DRAWS[shard::SHARDS] for row in case(family, draw, sources)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=family, arm=arm, draws=len(group), approved=sum(row["approved"] for row in group),
                          **{field: mean(row[field] for row in group) for field in
                             ("proposed_programs", "changed_orderings", "tested_programs", "positive_programs",
                              "initial_rewards", "later_rewards", "released")}))
    write_csv(output / "temporal-transfer.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("collect", "evaluate"):
        runner = commands.add_parser(command)
        runner.add_argument("--family", choices=WORLDS, required=True)
        runner.add_argument("--output", type=Path, required=True)
        if command == "evaluate":
            runner.add_argument("--input", type=Path, required=True)
            runner.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.family, args.output)
    else:
        evaluate(args.family, args.input, args.shard, args.output)
