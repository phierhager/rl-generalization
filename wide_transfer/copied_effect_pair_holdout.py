"""Compare held command pairs with the same number of omitted transitions."""

import argparse
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.copied_effect_geometry import fit_geometry
from wide_transfer.copied_effects_development import (Effects, EffectPolicy, PairedProbe, WORLDS, macros, observations,
                                                     stage)
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.temporal_portfolio_panel import REGIMES
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "flat_pack"
ARMS = ("omitted_pairs", "omitted_transitions")
DRAWS = range(1063200, 1063208)
ENGINEERING, SHARDS = 1063260, 4


def collect(regime, seed):
    environment = expose_public(WORLDS[FAMILY](FAMILY, regime, 0, seed))
    ledger = PayoffObserver(environment)
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
        schedule = Random(f"pairs:{seed}")
        pairs, trials = list(product(actions, repeat=2)), []
        while world.spent < BUDGET.fit:
            schedule.shuffle(pairs)
            for commands in pairs:
                if world.spent >= BUDGET.fit:
                    break
                controller = PairedProbe(commands, interface.horizon, actions, interface.fallback, schedule)
                trials.append(episode(world, BUDGET.fit, controller))
        if world.spent != BUDGET.fit or environment.blocked:
            raise ValueError("paired exploration exceeded the protected experiment")
        return interface, observations(trials, actions), any(payout.reward < ledger.floor for payout in ledger.paid)
    finally:
        environment.close()


def partition(records, omitted, arm, seed):
    if arm == "omitted_pairs":
        return {pair: group for pair, group in records.items() if pair not in omitted}
    rng = Random(f"transition-holdout:{seed}")
    retained = {}
    for fold in (0, 1, 2):
        units = [(pair, row) for pair, group in records.items() for row in group if row[0] == fold]
        keep = sum(pair not in omitted for pair, _ in units)
        for pair, row in rng.sample(units, keep):
            retained.setdefault(pair, []).append(row)
    return retained


def learn(records, phase):
    fitting = [row for group in records.values() for row in group if row[0] != 2]
    _, before, after, _ = (np.asarray(column) for column in zip(*fitting, strict=True))
    binary = (((before == 0) | (before == 1)) & ((after == 0) | (after == 1))).all(axis=0)
    immutable = binary & (before == after).all(axis=0)
    written = np.flatnonzero(binary & (before <= after).all(axis=0) & ((after > before).sum(axis=0) >= 4))
    geometry, checks = fit_geometry(records, written, immutable)
    if geometry is None:
        return None
    return Effects(*phase, tuple(np.flatnonzero(immutable)), tuple(written), {}, 0, geometry, checks)


def factual(model, rows, omitted, reference):
    positive, definite, contradictory = 0, 0, 0
    for first, second in omitted:
        for _, before, after, _ in rows[first, second]:
            changed = set(reference[after[reference] > before[reference]])
            if not changed:
                continue
            positive += 1
            if model is None:
                continue
            fit = model.geometry
            if first not in fit.pieces or second not in fit.positions:
                continue
            predicted = fit.predict(before, first, second)
            if predicted is not None:
                definite += 1
                contradictory += set(field for index, field in enumerate(model.written) if predicted & (1 << index)) != changed
    return positive, definite, contradictory


def deployed_pairs(trials, model, omitted, fallback):
    novel = total = 0
    for trial in trials:
        before = trial.observation
        for _, action, result in trial.trace:
            if isinstance(before, PublicVector) and action != fallback:
                first = model.assigned.get(raw(before)[model.phase])
                if first is not None:
                    novel += (first, action) in omitted
                    total += 1
            before = result.observation
    return novel, total


def case(regime, draw):
    seed = f"copied-pair-holdout:{FAMILY}:{draw}"
    interface, groups, loss = collect(regime, seed)
    phase = stage([group for index, group in enumerate(groups) if index % 3 != 2])
    if phase is None:
        raise ValueError("the assumption probe did not find the protected command phase")
    records = macros(groups, *phase)
    windows = [row for group in records.values() for row in group]
    _, before, after, _ = (np.asarray(column) for column in zip(*windows, strict=True))
    binary = (((before == 0) | (before == 1)) & ((after == 0) | (after == 1))).all(axis=0)
    reference = np.flatnonzero(binary & (before <= after).all(axis=0) & (after > before).any(axis=0))
    rng = Random(f"pair-holdout:{seed}")
    omitted = frozenset(rng.sample(sorted(records), len(records) // 4))
    for arm in ARMS:
        retained = partition(records, omitted, arm, seed)
        model = learn(retained, phase)
        tested, predicted, wrong = factual(model, records, omitted, reference)
        certified, value, novel, attempted = False, interface.fixed_retreat, 0, 0
        assessed_loss = False
        if model is not None:
            policy = DeadlineController(EffectPolicy(model, interface.fallback, "factorized_writes"))
            value, _, certified, results = assess(WORLDS[FAMILY], FAMILY, regime, seed, policy)
            novel, attempted = deployed_pairs(results, model, omitted, interface.fallback)
            assessed_loss = any(trial.returned < interface.fixed_retreat for trial in results)
        yield dict(family=FAMILY, regime=regime, draw=draw, arm=arm, withheld_pairs=len(omitted),
                   fitting_examples=sum(len(group) for group in retained.values()), offered=model is not None,
                   write_tests=tested, write_predictions=predicted, contradictory_predictions=wrong,
                   proposed_held_pairs=novel, proposed_pairs=attempted, certified=certified,
                   value=value, released=value if certified else interface.fixed_retreat, paid_loss=loss or assessed_loss)


def study(shard, output, smoke):
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    modes = ("stationary",) if smoke else REGIMES
    rows = [row for draw, regime in product(draws, modes) for row in case(regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.shard, args.output, args.smoke)
