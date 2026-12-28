"""Test whether delayed progress forecasts improve a protected policy choice."""

import argparse
from csv import DictReader
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.experiment import identifier
from online_study.learning import Controller, Representation
from wide_transfer import evidence_frontier_panel as design
from wide_transfer.core import episode
from wide_transfer.delayed_progress import LAGS, ProgressPolicy, fit_goal, response_models, trajectories
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import PortfolioFit
from wide_transfer.verify import ROOT


FAMILIES = tuple(design.WITNESSES)
DRAWS, ENGINEERING, SHARDS = range(1073500, 1073532), 1073560, 4
ARMS = ("portfolio", "direct_return", "immediate_progress", "delayed_progress")
DISCOVERY, GOAL_CHECK, RESPONSE = 4096, 2048, 4096
AUDIT, RESETS = 4096, 32
MIN_LIFT = .075
REGISTRATION = ROOT / "wide_transfer" / "delayed-progress-development-ready.json"
SOURCES = (
    ".github/workflows/wide-transfer-delayed-progress.yml", "WIDE_TRANSFER_DELAYED_PROGRESS.md",
    "wide_transfer/delayed_progress.py", "wide_transfer/delayed_progress_development.py",
    "confirmatory/requirements-core.txt",
)


class Uniform:
    def __init__(self, actions, seed):
        self.actions, self.random = actions, Random(seed)

    def action(self, _):
        return self.random.choice(self.actions)

    def learn(self, *_):
        pass


def manifest():
    return dict(task_seal=design.lock(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(REGISTRATION) != manifest():
        raise ValueError("the development settings differ from the registration")
    return file_hash(REGISTRATION)


def collect(world, fit, actions, cap, reference, seed, budget):
    end = world.spent + budget
    uniform = Uniform(actions, seed)
    trials = []
    while world.spent + cap <= end:
        trial = episode(world, end, explore=uniform)
        fit.learn(trial)
        trials.append(trial)
    while world.spent < end:
        episode(world, end, reference)
    return trials


def digest(trials):
    def reading(observation):
        return observation.public.tolist() if isinstance(observation, PublicVector) else int(observation)

    return identifier([(reading(trial.observation), [(command, reading(outcome.observation), outcome.reward, outcome.done)
                                                      for _, command, outcome in trial.trace]) for trial in trials])


def policies(source, seed):
    native = source("training")
    try:
        world = CheckedTrials(native)
        interface = world.interface
        floor, horizon, fallback = interface.fixed_retreat, interface.horizon, interface.fallback
        actions = tuple(action for action in interface.protected if action != fallback and action in interface.deployment)
        reference = Controller(Representation(), fallback)
        payments = PayoffObserver(native)
        fit = PortfolioFit(interface, seed, floor)
        fit.advance(world, DISCOVERY, DISCOVERY)
        discovery = list(trajectories(fit.trials, actions, floor))
        cap = horizon + 1
        labels = collect(world, fit, actions, cap, reference, f"goal-check:{seed}", GOAL_CHECK)
        goal, label_error = fit_goal(discovery, list(trajectories(labels, actions, floor)))
        probes = collect(world, fit, actions, cap, reference, f"response:{seed}", RESPONSE)
        models, reduction = response_models(list(trajectories(probes, actions, floor)), goal, horizon, len(actions))
        if world.spent != DISCOVERY + GOAL_CHECK + RESPONSE or native.blocked:
            raise ValueError("the common archive violated its protected budget")
        bank = build_bank(fit)
        metadata = dict(source=digest(fit.trials), fit_interactions=world.spent,
                        discovery_positives=sum(trace.gain > .05 for trace in discovery), goal_error=label_error,
                        goal_fields=len(goal.fields) if goal else 0, goal_check_episodes=len(labels), probe_episodes=len(probes),
                        paid_loss=any(payment.reward < floor for payment in payments.paid))
    finally:
        native.close()

    ranking = source("screen")
    try:
        payments = PayoffObserver(ranking)
        name, _ = screen(CheckedTrials(ranking), bank, BUDGET.screen, BUDGET)
        if ranking.blocked or ranking.spent > BUDGET.screen:
            raise ValueError("portfolio screening violated the protected budget")
        metadata.update(screen_interactions=ranking.spent,
                        paid_loss=metadata["paid_loss"] or any(payment.reward < floor for payment in payments.paid))
    finally:
        ranking.close()

    direct = DeadlineController(ProgressPolicy(models, actions, fallback, horizon, None) if models else reference)
    candidates = dict(portfolio=bank[name], direct_return=direct)
    eligible = set(candidates) if models else {"portfolio"}
    if goal is not None and models:
        held = reduction[1:].reshape(len(LAGS), len(goal.fields))
        for arm, window in (("immediate_progress", held[:1]), ("delayed_progress", held[1:])):
            improvement = float(window.mean(axis=0).min())
            metadata[f"{arm}_held_loss_reduction"] = improvement
            if improvement > 0:
                candidates[arm] = DeadlineController(ProgressPolicy(models, actions, fallback, horizon, arm.split("_")[0]))
                eligible.add(arm)
    return reference, candidates, eligible, metadata


def assess(source, candidate, reference):
    audit = source("audit")
    try:
        payments = PayoffObserver(audit)
        proof = normalized_audit(audit, candidate, reference, AUDIT, len(ARMS), 0.)
        interactions = audit.spent
        floor = audit.interface.fixed_retreat
        audit_loss = any(payment.reward < floor for payment in payments.paid)
        if audit.blocked or interactions > AUDIT:
            raise ValueError("the fresh policy audit violated its protected budget")
    finally:
        audit.close()

    evaluation = source("assessment")
    try:
        world = CheckedTrials(evaluation)
        cap = world.interface.horizon + 1
        trials = [episode(world, world.spent + cap, candidate) for _ in range(RESETS)]
        if evaluation.blocked or len(trials) != RESETS:
            raise ValueError("a policy violated its assessment contract")
        value = mean(trial.returned for trial in trials)
        commands = sum(action != world.interface.fallback for trial in trials for _, action, _ in trial.trace)
    finally:
        evaluation.close()
    approved = proof["bound"] > 0
    return dict(approved=approved, audit_bound=proof["bound"], audit_interactions=interactions, audit_loss=audit_loss,
                assessed=value, released=value if approved else floor, assessment_commands=commands)


def case(family, regime, draw):
    seed = f"delayed-progress:{family}:{draw}"

    def source(stage):
        return expose_public(design.NativeEpisodes(family, regime, 0, f"{stage}:{seed}"))

    reference, candidates, eligible, common = policies(source, seed)
    checked = {arm: assess(source, policy, reference) for arm, policy in candidates.items()}
    comparison = mean(design.feasible_values(family, regime, f"assessment:{seed}", RESETS))
    for arm in ARMS:
        row = checked.get(arm, checked["direct_return"])
        yield dict(family=family, regime=regime, draw=draw, arm=arm, offered=arm in eligible,
                   witness=comparison, **common, **row)


def run(family, shard, output, engineering):
    seal = design.lock() if engineering else lock()
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    laws = design.regimes(family)
    rows = [row for draw, law in product(draws, laws) for row in case(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "draws.csv"
    write_csv(path, rows)
    write_json(output / "receipt.json", dict(sha256=file_hash(path), lock=seal, family=family, shard=shard, rows=len(rows)))


def read_partitions(source):
    seal = lock()
    expected = set(product(FAMILIES, range(SHARDS)))
    counts = set()
    for path in sorted(source.rglob("draws.csv")):
        receipt = read_json(path.with_name("receipt.json"))
        family, shard = receipt["family"], receipt["shard"]
        key = family, shard
        if key not in expected or key in counts or receipt["lock"] != seal or receipt["sha256"] != file_hash(path):
            raise ValueError(f"unverified development partition {key}")
        counts.add(key)
        with path.open(newline="") as handle:
            records = list(DictReader(handle))
        rows = {(row["regime"], int(row["draw"]), row["arm"]): row for row in records if row["family"] == family}
        registered = set(product(design.regimes(family), DRAWS[shard::SHARDS], ARMS))
        if rows.keys() != registered or len(rows) != len(records) or len(rows) != receipt["rows"]:
            raise ValueError(f"unexpected development draw registry for {key}")
        yield from rows.values()
    if counts != expected:
        raise ValueError("the development report requires all registered partitions")


def summarize(source, output):
    rows = {(row["family"], row["regime"], int(row["draw"]), row["arm"]): row for row in read_partitions(source)}
    cells, effects = [], []
    for family in FAMILIES:
        laws = design.regimes(family)
        for law, draw in product(laws, DRAWS):
            inputs = [rows[family, law, draw, arm] for arm in ARMS]
            if len({row["source"] for row in inputs}) != 1 or any(int(row["fit_interactions"]) != DISCOVERY + GOAL_CHECK + RESPONSE
                                                                 or int(row["audit_interactions"]) > AUDIT for row in inputs):
                raise ValueError("paired candidates used different evidence or exceeded their budget")
        for law, arm in product(laws, ARMS):
            group = [rows[family, law, draw, arm] for draw in DRAWS]
            cells.append(dict(family=family, regime=law, arm=arm, draws=len(group),
                              **{field: sum(row[field] == "True" for row in group)
                                 for field in ("offered", "approved", "paid_loss", "audit_loss")},
                              **{field: mean(float(row[field]) for row in group)
                                 for field in ("assessed", "released", "audit_interactions", "goal_fields",
                                               "discovery_positives", "witness")}))
        for control in ("direct_return", "immediate_progress"):
            differences = [mean(float(rows[family, law, draw, "delayed_progress"]["released"])
                                - float(rows[family, law, draw, control]["released"]) for law in laws) for draw in DRAWS]
            wins = sum(delta > 1e-12 for delta in differences)
            p = float(binomtest(wins, len(DRAWS), alternative="greater").pvalue)
            lift = mean(differences)
            effects.append(dict(family=family, control=control, draws=len(DRAWS), wins=wins, released_lift=lift,
                                p=p, passes=p <= .05 / (2 * len(FAMILIES)) and lift >= MIN_LIFT))
    qualified = [family for family in FAMILIES if all(row["passes"] for row in effects if row["family"] == family)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired-effects.csv", effects)
    paid_losses = sum(row["paid_loss"] + row["audit_loss"] for row in cells)
    write_json(output / "verdict.json", dict(rows=len(rows), qualified=qualified, paid_loss_rows=paid_losses,
                                             passes=not paid_losses and len(qualified) >= 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cases = commands.add_parser("run")
    cases.add_argument("--family", choices=FAMILIES, required=True)
    cases.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    cases.add_argument("--output", type=Path, required=True)
    cases.add_argument("--engineering", action="store_true")
    report = commands.add_parser("report")
    report.add_argument("--source", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    (run if args.pop("command") == "run" else summarize)(**args)
