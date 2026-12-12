"""Measure chance discovery from protected states along independently feasible paths."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock
from wide_transfer.live_response_witness import (FAMILIES, FishWitness, InterceptionWitness, PackingWitness)
from wide_transfer.panel import REGIMES
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1042300, 1042332)
FRACTIONS = (0, 2, 4, 6, 7)
REPEATS = 8
ARMS = ("native_prefix", "shuffled_prefix")


def reference(family, mode, seed):
    environment = LiveResponseEpisodes(family, mode, 0, seed)
    try:
        world = CheckedTrials(environment)
        task = environment.task
        if family == "bin_pack":
            teacher = PackingWitness(task, mode)
        elif family == "breakout":
            teacher = InterceptionWitness(task, mode)
        else:
            teacher = FishWitness(task, mode, Random(f"guide:{seed}").getrandbits(32))
        public = [int(world.reset())]
        commands = []
        for remaining in range(world.interface.horizon, 0, -1):
            command = teacher.action(world.interface.fallback) if remaining > 1 else world.interface.fallback
            commands.append(command)
            _, outcome = world.step(command)
            public.append(int(outcome.observation))
            if outcome.done:
                break
        if environment.blocked:
            raise ValueError("native prefix left the protected command catalogue")
        return commands, public, outcome.reward, world.interface.fixed_retreat
    finally:
        environment.close()


def continuation(family, mode, seed, commands, expected, suffix_seed):
    environment = LiveResponseEpisodes(family, mode, 0, seed)
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        allowed = tuple(sorted((set(interface.deployment) & set(interface.protected)) - {interface.fallback}))
        rng = Random(suffix_seed)
        token = world.reset()
        if expected is not None and int(token) != expected[0]:
            raise ValueError("the native prefix and replay reset to different observations")
        for index, command in enumerate(commands, 1):
            _, outcome = world.step(command)
            if expected is not None and int(outcome.observation) != expected[index]:
                raise ValueError("same-seed native prefix replay changed the public trajectory")
            if outcome.done:
                if expected is not None:
                    raise ValueError("an eligible native prefix must end before payoff or termination")
                return outcome.reward, False, world.spent
        for remaining in range(interface.horizon - len(commands), 0, -1):
            command = rng.choice(allowed) if remaining > 1 else interface.fallback
            _, outcome = world.step(command)
            if outcome.done:
                break
        if environment.blocked or world.spent > interface.horizon + 1:
            raise ValueError("the suffix exceeded the registered command catalogue or deadline")
        return outcome.reward, True, world.spent
    finally:
        environment.close()


def case(family, mode, draw):
    seed = f"native-prefix-discovery:{family}:{draw}"
    commands, expected, payoff, floor = reference(family, mode, seed)
    eligible = payoff > floor
    for eighths in FRACTIONS:
        length = eighths * len(commands) // 8 if eligible else 0
        prefix = commands[:length]
        for arm in ARMS:
            values, viable, changed, costs = [], 0, 0, []
            if eligible:
                for sample in range(REPEATS):
                    used = prefix.copy()
                    if arm == "shuffled_prefix":
                        Random(f"order:{seed}:{eighths}:{sample}").shuffle(used)
                    public = expected[:length + 1] if arm == "native_prefix" else None
                    value, survived, spent = continuation(family, mode, seed, used, public, f"suffix:{seed}:{eighths}:{sample}")
                    costs.append(spent)
                    values.append(value)
                    viable += survived
                    changed += used != prefix
            yield dict(family=family, regime=mode, draw=draw, eighths=eighths, arm=arm, eligible=eligible, length=length,
                       source_return=payoff, trials=len(values), survived=viable, shuffled=changed, steps=sum(costs),
                       positive=sum(value > floor for value in values), value=mean(values) if values else None)


def study(family, mode, output):
    lock()
    rows = [item for draw in DRAWS for item in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    result = []
    for eighths in FRACTIONS:
        for arm in ARMS:
            group = [r for r in rows if (r["eighths"], r["arm"]) == (eighths, arm)]
            result.append(dict(family=family, regime=mode, eighths=eighths, arm=arm, draws=len(group),
                               eligible=sum(r["eligible"] for r in group), source_return=mean(r["source_return"] for r in group),
                               value=mean(scores) if (scores := [r["value"] for r in group if r["value"] is not None]) else None,
                               **{field: sum(r[field] for r in group) for field in ("trials", "survived", "shuffled", "steps", "positive")}))
    write_csv(output / "prefix-discovery-witness.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.regime, args.output)
