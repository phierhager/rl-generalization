"""Compare goal discovery under matched public coordinates and orthogonal mixtures."""

import argparse
from csv import DictReader
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.learning import Controller, Representation
from wide_transfer import evidence_frontier_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import compare
from wide_transfer.delayed_progress import Goal, ProgressPolicy, Trace, fit_goal as axis_goal, response_models, trajectories
from wide_transfer.delayed_progress_development import DISCOVERY, FAMILIES, GOAL_CHECK, RESETS, RESPONSE, collect, digest
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.progress_reuse_development import controller, lock as reuse_lock
from wide_transfer.projected_progress import Coordinates, ProjectedGoal, canonical_coordinates, fit_goal as projected_goal
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import PortfolioFit
from wide_transfer.verify import ROOT


DRAWS, ENGINEERING, SHARDS = range(1073700, 1073732), 1073760, 4
VIEWS = ("native", "orthogonal")
ARMS = ("direct_return", "axis_progress", "projected_progress")
FIT, MIN_LIFT, PRESERVE = DISCOVERY + GOAL_CHECK + RESPONSE, .075, -.0375
AUDIT, SWITCH = 2048, 2048
REGISTRATION = ROOT / "wide_transfer" / "projected-progress-development-ready.json"
SOURCES = (
    ".github/workflows/wide-transfer-projected-progress.yml", "WIDE_TRANSFER_PROJECTED_PROGRESS.md",
    "wide_transfer/projected_progress.py", "wide_transfer/projected_progress_development.py",
    "confirmatory/requirements-core.txt",
)


def manifest():
    return dict(reuse=reuse_lock(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(REGISTRATION) != manifest():
        raise ValueError("the representation comparison differs from its registration")
    return file_hash(REGISTRATION)


def collect_common(family, law, seed):
    native = expose_public(design.NativeEpisodes(family, law, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(native)
        interface = world.interface
        floor, horizon, fallback = interface.fixed_retreat, interface.horizon, interface.fallback
        actions = tuple(action for action in interface.protected if action != fallback and action in interface.deployment)
        reference = Controller(Representation(), fallback)
        fit = PortfolioFit(interface, seed, floor)
        payments = PayoffObserver(native)
        fit.advance(world, DISCOVERY, DISCOVERY)
        old = list(trajectories(fit.trials, actions, floor))
        labels = collect(world, fit, actions, horizon + 1, reference, f"labels:{seed}", GOAL_CHECK)
        validation = list(trajectories(labels, actions, floor))
        probes = collect(world, fit, actions, horizon + 1, reference, f"commands:{seed}", RESPONSE)
        randomized = list(trajectories(probes, actions, floor))
        if world.spent != FIT or native.blocked or not randomized:
            raise ValueError("the shared numerical archive did not meet its interaction or command limits")
        common = dict(source=digest(fit.trials), fit_interactions=world.spent,
                      paid_training_loss=any(payment.reward < floor for payment in payments.paid))
        return interface, actions, reference, (old, validation, randomized), common
    finally:
        native.close()


@dataclass(frozen=True)
class CanonicalGoal:
    goal: Goal | ProjectedGoal
    coordinates: Coordinates

    @property
    def fields(self):
        return self.goal.fields

    def levels(self, frames):
        return self.goal.levels(self.coordinates.restore(frames))


class CanonicalPolicy(Controller):
    def __init__(self, base, coordinates):
        super().__init__(Representation(), base.fallback)
        self.base, self.coordinates = base, coordinates

    def action(self, context, remaining, abort=False):
        observation = context[0]
        if abort or not isinstance(observation, PublicVector):
            return self.fallback
        encoded = np.round(self.coordinates.encode(raw(observation)), 10)
        visible = PublicVector(int(observation), np.r_[encoded, np.zeros_like(encoded)])
        return self.base.action((visible,), remaining)


def mix_observations(native, matrix):
    read = native.task.encoder.read

    def transformed(values, revision=False):
        original = read(values, revision)
        visible = (original.public.reshape(2, -1) @ matrix).ravel()
        return PublicVector(int(original), visible)

    native.task.encoder.read = transformed
    return native


def candidates(interface, actions, reference, traces, matrix):
    old, validation, probes = ([Trace(trace.frames @ matrix, trace.commands, trace.gain) for trace in group]
                               for group in traces)
    coordinates = canonical_coordinates(probes)
    if coordinates is None:
        retreat = DeadlineController(reference)
        return {arm: (retreat, None, None, 0) for arm in ARMS}, 0
    encoded = [Trace(np.round(coordinates.encode(trace.frames), 10), trace.commands, trace.gain) for trace in probes]
    models, _ = response_models(encoded, None, interface.horizon, len(actions))
    direct = DeadlineController(ProgressPolicy(models, actions, reference.fallback, interface.horizon, None) if models else reference)
    choices = dict(direct_return=(direct, bool(models), None, 0))
    for name, infer in (("axis_progress", axis_goal), ("projected_progress", projected_goal)):
        goal, error = infer(old, validation)
        wrapped = CanonicalGoal(goal, coordinates) if goal else None
        candidate, style = controller(interface, actions, encoded, wrapped, direct)
        choices[name] = candidate, style, error, len(goal.fields) if goal else 0
    return {arm: (DeadlineController(CanonicalPolicy(policy.base, coordinates)), style, error, size)
            for arm, (policy, style, error, size) in choices.items()}, coordinates.axes.shape[1]


def assess(source, policy, reference):
    audit = source("audit")
    try:
        payments = PayoffObserver(audit)
        floor = audit.interface.fixed_retreat
        proof = normalized_audit(audit, policy, reference, AUDIT, len(ARMS), 0.)
        cost = audit.spent
        audit_loss = any(payment.reward < floor for payment in payments.paid)
        if audit.blocked or cost > AUDIT:
            raise ValueError("the representation audit exceeded the protected budget")
    finally:
        audit.close()
    evaluation = source("assessment")
    try:
        world = CheckedTrials(evaluation)
        cap = world.interface.horizon + 1
        payout = mean(episode(world, world.spent + cap, policy).returned for _ in range(RESETS))
        if evaluation.blocked:
            raise ValueError("a candidate left the assessment command catalogue")
    finally:
        evaluation.close()
    approved = proof["bound"] > 0
    return dict(approved=approved, audit_loss=audit_loss, audit_interactions=cost,
                assessed=payout, released=payout if approved else floor)


def replacement(source, baseline, candidate, seed):
    native = source("relative")
    try:
        world = CheckedTrials(native)
        evidence = compare(world, baseline, candidate, SWITCH, seed, attempt=len(ARMS), stop_on_disagreement=True)
        if native.blocked or world.spent > SWITCH:
            raise ValueError("the relative audit exceeded its protected budget")
        return evidence.disagreement_time is not None, bool(evidence.paid_losses), world.spent
    finally:
        native.close()


def case(family, law, draw):
    seed = f"projected-progress:{family}:{draw}"
    interface, actions, reference, traces, common = collect_common(family, law, seed)
    width = traces[-1][0].frames.shape[1]
    rng = np.random.default_rng(draw)
    matrix, _ = np.linalg.qr(rng.standard_normal((width, width)))
    for view, transform in zip(VIEWS, (np.eye(width), matrix), strict=True):
        def source(stage):
            native = expose_public(design.NativeEpisodes(family, law, 0, f"{stage}:{seed}"))
            return mix_observations(native, transform)

        proposed, rank = candidates(interface, actions, reference, traces, transform)
        direct = proposed["direct_return"][0]
        base = assess(source, direct, reference)
        for arm, (policy, style, error, fields) in proposed.items():
            screened = arm != "direct_return" and bool(style)
            measured = assess(source, policy, reference) if screened else base.copy()
            accepted, switch_loss, switch_cost = False, False, 0
            if screened and measured["approved"]:
                if base["approved"]:
                    accepted, switch_loss, switch_cost = replacement(source, direct, policy, f"relative:{seed}")
                else:
                    accepted = True
            if not accepted:
                measured["released"] = base["released"]
            yield dict(family=family, regime=law, draw=draw, view=view, arm=arm, goal_error=error, goal_fields=fields,
                       response_style=style if arm != "direct_return" else None, response_rank=rank, offered=bool(style),
                       replacement=accepted, switch_loss=switch_loss, switch_interactions=switch_cost,
                       baseline_audit_loss=base["audit_loss"], baseline_audit_interactions=base["audit_interactions"],
                       **common, **measured)


def run(family, shard, output, engineering):
    seal = reuse_lock() if engineering else lock()
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    rows = [row for draw, law in product(draws, design.regimes(family)) for row in case(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "draws.csv"
    write_csv(path, rows)
    write_json(output / "receipt.json", dict(sha256=file_hash(path), lock=seal, family=family, shard=shard, rows=len(rows)))


def read_partitions(source):
    seal = lock()
    expected, present = set(product(FAMILIES, range(SHARDS))), set()
    for path in sorted(source.rglob("draws.csv")):
        receipt = read_json(path.with_name("receipt.json"))
        family, shard = receipt["family"], receipt["shard"]
        key = family, shard
        if key not in expected or key in present or receipt["lock"] != seal or receipt["sha256"] != file_hash(path):
            raise ValueError(f"unverified representation partition {key}")
        present.add(key)
        with path.open(newline="") as handle:
            records = list(DictReader(handle))
        rows = {(r["regime"], int(r["draw"]), r["view"], r["arm"]): r for r in records if r["family"] == family}
        if rows.keys() != set(product(design.regimes(family), DRAWS[shard::SHARDS], VIEWS, ARMS)) or len(rows) != len(records) or len(rows) != receipt["rows"]:
            raise ValueError(f"unexpected representation draw registry for {key}")
        yield from rows.values()
    if present != expected:
        raise ValueError("the representation report requires every source partition")


def summarize(source, output):
    rows = {(r["family"], r["regime"], int(r["draw"]), r["view"], r["arm"]): r for r in read_partitions(source)}
    cells, effects = [], []
    for family in FAMILIES:
        laws = design.regimes(family)
        for law, draw in product(laws, DRAWS):
            paired = [rows[family, law, draw, view, arm] for view, arm in product(VIEWS, ARMS)]
            if len({row["source"] for row in paired}) != 1 or any(int(row["fit_interactions"]) != FIT for row in paired):
                raise ValueError("paired views used different original trajectories or interaction budgets")
            if any(max(int(row["audit_interactions"]), int(row["baseline_audit_interactions"])) > AUDIT
                   or int(row["switch_interactions"]) > SWITCH for row in paired):
                raise ValueError("a representation comparison exceeded its registered audit budgets")
        for law, view, arm in product(laws, VIEWS, ARMS):
            group = [rows[family, law, draw, view, arm] for draw in DRAWS]
            cells.append(dict(family=family, regime=law, view=view, arm=arm, draws=len(group),
                              **{key: sum(r[key] == "True" for r in group)
                                 for key in ("offered", "approved", "replacement", "paid_training_loss", "audit_loss",
                                             "baseline_audit_loss", "switch_loss")},
                              **{key: mean(float(r[key]) for r in group)
                                 for key in ("released", "assessed", "goal_fields", "response_rank", "audit_interactions", "switch_interactions")}))

        def payout(law, draw, view, arm):
            return float(rows[family, law, draw, view, arm]["released"])

        least_preserved = min(mean(payout(law, draw, "orthogonal", "projected_progress")
                                   - payout(law, draw, "native", "projected_progress") for draw in DRAWS) for law in laws)
        for control in ("axis_progress", "direct_return"):
            improvements = [mean(payout(law, draw, "orthogonal", "projected_progress")
                                 - payout(law, draw, "orthogonal", control) for law in laws) for draw in DRAWS]
            wins = sum(value > 1e-12 for value in improvements)
            p = float(binomtest(wins, len(DRAWS), alternative="greater").pvalue)
            lift = mean(improvements)
            effects.append(dict(family=family, control=control, draws=len(DRAWS), wins=wins, rotated_lift=lift,
                                minimum_preservation=least_preserved, p=p,
                                passes=p <= .05 / (2 * len(FAMILIES)) and lift >= MIN_LIFT and least_preserved >= PRESERVE))
    qualified = [family for family in FAMILIES if all(row["passes"] for row in effects if row["family"] == family)]
    paid = sum(row["paid_training_loss"] + row["audit_loss"] + row["baseline_audit_loss"] + row["switch_loss"] for row in cells)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired-effects.csv", effects)
    write_json(output / "verdict.json", dict(rows=len(rows), qualified=qualified, paid_loss_rows=paid,
                                             passes=not paid and len(qualified) >= 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    workers = commands.add_parser("run")
    workers.add_argument("--family", choices=FAMILIES, required=True)
    workers.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    workers.add_argument("--output", type=Path, required=True)
    workers.add_argument("--engineering", action="store_true")
    report = commands.add_parser("report")
    report.add_argument("--source", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    (run if args.pop("command") == "run" else summarize)(**args)
