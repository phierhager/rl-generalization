"""Test whether checked observation repairs preserve a frozen policy's gain."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.learned_readout_memory_development import DESIGNS, FIT, MASK_FIT, learn, native, probes, raw
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.reused_feedback_probes_development import SharedProbeFit
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.temporal_portfolio_learner import restore
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import NumericalTokens


FAMILIES = ("cleaner", "dots_and_boxes", "sudoku")
ARMS = ("full", "masked", "last_seen", "current_event", "persistent_event")
DRAWS = range(1060200, 1060208)
SHARDS = 4
SMOKE = 1060260
AUDIT = 4096
RESETS = 48


def attach(environment, fields, stable, method):
    if method in ("full", "masked"):
        return environment
    original = environment.task.encoder
    encoder = NumericalTokens(original.low, original.high)
    reset, step = environment.reset, environment.step
    estimates = {}

    def complete(observation, action):
        observed = raw(observation)
        event = (*observed[stable], action)
        recovered = observed.copy()
        for field in fields:
            value = field.predict(observed, event, estimates[field.index], method)
            estimates[field.index] = recovered[field.index] = value
        change = np.zeros_like(recovered) if encoder.previous is None else recovered - encoder.previous
        return PublicVector(encoder.read(recovered), np.r_[recovered, change])

    def reset_arm():
        encoder.reset()
        estimates.update((field.index, field.reset) for field in fields)
        return complete(reset(), -1)

    def step_arm(action):
        executed, result = step(action)
        if isinstance(result.observation, PublicVector):
            result = result._replace(observation=complete(result.observation, executed))
        return executed, result

    environment.reset, environment.step = reset_arm, step_arm
    return environment


def fit_records(trials):
    starts, transitions = [], []
    for trial in trials:
        state = raw(trial.observation)
        fold = len(starts) % 2
        starts.append(state)
        for _, action, result in trial.trace:
            if not isinstance(result.observation, PublicVector):
                break
            following = raw(result.observation)
            transitions.append((state, following, action, fold))
            state = following
    before, after, action, folds = zip(*transitions, strict=True)
    return tuple(np.asarray(rows) for rows in (starts, before, after, action, folds))


def source(family, seed):
    world = native(family, "stationary", f"training:{seed}")
    try:
        checked = CheckedTrials(world)
        model = SharedProbeFit(world.interface, f"fit:{seed}", world.interface.fixed_retreat, True,
                               "competing_assignments", "history_portfolio")
        model.advance(checked, FIT, FIT)
        pool = build_bank(model)
        evidence = fit_records(model.trials)
        if world.blocked or world.spent != FIT:
            raise ValueError("the common policy fit exceeded the protected budget")
    finally:
        world.close()
    ranking = native(family, "stationary", f"screen:{seed}")
    try:
        chosen, _ = screen(CheckedTrials(ranking), pool, BUDGET.screen, BUDGET)
        if ranking.blocked or ranking.spent > BUDGET.screen:
            raise ValueError("the common policy screen exceeded its protected budget")
        return chosen, pool[chosen].record(), (*evidence, FIT), ranking.spent
    finally:
        ranking.close()


def assess(family, seed, record, arm, fields, stable):
    regime = "stationary" if arm == "full" else "observation"
    checking = attach(native(family, regime, f"checking:{seed}"), fields, stable, arm)
    paid = PayoffObserver(checking)
    try:
        horizon = checking.interface.horizon
        reference = Controller(Representation(), checking.interface.fallback)
        audit = normalized_audit(checking, restore(record, horizon), reference, AUDIT, 1, 0.)
        cost = checking.spent
        if checking.blocked or cost > AUDIT:
            raise ValueError("readout repair used an unprotected action or exceeded its audit allocation")
    finally:
        checking.close()
    scoring = attach(native(family, regime, f"assessment:{seed}"), fields, stable, arm)
    try:
        world = CheckedTrials(scoring)
        candidate = restore(record, horizon)
        trials = [episode(world, world.spent + horizon + 1, candidate) for _ in range(RESETS)]
        if scoring.blocked:
            raise ValueError("the frozen candidate left the protected catalogue")
    finally:
        scoring.close()
    approved = audit["bound"] > 0
    estimate = mean(trial.returned for trial in trials)
    return dict(approved=approved, reason=audit["reason"], audit=cost, value=estimate,
                released=estimate if approved else paid.floor, guards=sum(bool(trial.alarm) for trial in trials),
                paid_loss=any(outcome.reward < paid.floor for outcome in paid.paid))


def case(family, draw):
    seed = f"readout-policy-transfer:{family}:{draw}"
    choice, record, original, screened = source(family, seed)
    edited = probes(family, "observation", f"calibration:{seed}", MASK_FIT)
    fields, stable = learn(original, edited)
    for arm in ARMS:
        yield dict(family=family, draw=draw, arm=arm, selected=choice, policy=identifier(record), fit=FIT, screened=screened,
                   calibration=edited[-1], recovered_fields=sum(bool(field.guards) for field in fields),
                   **assess(family, seed, record, arm, fields, stable))


def study(family, shard, output, smoke):
    DESIGNS[family].lock()
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw in draws for row in case(family, draw)]
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=family, arm=arm, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in ("approved", "paid_loss")},
                          **{key: mean(row[key] for row in group) for key in
                             ("audit", "value", "released", "guards", "recovered_fields")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "readout-policy-transfer.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
