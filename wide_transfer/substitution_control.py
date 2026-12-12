"""Prospective draft for fixed-count student interventions on a public reference."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from online_split_audit import lower_mean
from online_study.learning import Controller, Representation
from wide_transfer import checked_progress_panel as panel, logged_feedback
from wide_transfer.checked_progress_live import ABSOLUTE_AUDIT
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_response_learner import ATTEMPT_OFFSET
from wide_transfer.logged_feedback_control import logged_trials
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.witness_bank_control import candidate_bank


FIXED_SCHEDULES = ("fixed_eighth", "fixed_quarter", "fixed_half")
PAIRED_SCHEDULES = tuple((name, name.replace("fixed", "independent")) for name in FIXED_SCHEDULES)
SCHEDULES = ("reference", "one", "two", *(name for pair in PAIRED_SCHEDULES for name in pair), "student")
RESETS = 12
DRAWS = range(1074700, 1074892)
ENGINEERING = 1074899
SHARDS = 16
MANIFEST = ROOT / "wide_transfer" / "substitution-control-lock.json"
SOURCES = (
    ".github/workflows/wide-transfer-substitution-control.yml",
    "WIDE_TRANSFER_SUBSTITUTION_CONTROL.md",
    "wide_transfer/checked-progress-native-requirements.txt",
    "wide_transfer/logged_feedback.py",
    "wide_transfer/logged_feedback_control.py",
    "wide_transfer/substitution_control.py",
    "wide_transfer/witness_bank_control.py",
)


@dataclass(eq=False)
class Context:
    reference: object
    candidate: object
    slots: frozenset
    age: int


class ScheduleHistory:
    def __init__(self, reference, candidate, horizon, name, seed):
        self.reference = reference.representation
        self.candidate = candidate.representation
        self.horizon, self.name = horizon, name
        self.random = Random(seed)

    def slots(self):
        count = {
            "reference": 0, "one": 1, "two": 2, "student": self.horizon,
            "fixed_eighth": self.horizon // 8, "independent_eighth": self.horizon // 8,
            "fixed_quarter": self.horizon // 4, "independent_quarter": self.horizon // 4,
            "fixed_half": self.horizon // 2, "independent_half": self.horizon // 2,
        }[self.name]
        draws = [self.random.randrange(self.horizon) for _ in range(self.horizon)]
        order = self.random.sample(range(self.horizon), self.horizon)
        if self.name.startswith("independent"):
            count = sum(draw < count for draw in draws)
        return frozenset(order[:count])

    def start(self, observation):
        return Context(self.reference.start(observation), self.candidate.start(observation), self.slots(), 0)

    def advance(self, context, action, observation):
        reference = self.reference.advance(context.reference, action, observation)
        candidate = self.candidate.advance(context.candidate, action, observation)
        return Context(reference, candidate, context.slots, context.age + 1)


class SeenPublic:
    def __contains__(self, value):
        return isinstance(value, Context)


class ScheduledPolicy:
    def __init__(self, reference, candidate, horizon, name, seed):
        if reference.guards or candidate.guards:
            raise ValueError("this comparison composes guard-free feedback controllers")
        self.reference, self.candidate = reference, candidate
        self.fallback = reference.fallback
        self.representation = ScheduleHistory(reference, candidate, horizon, name, seed)
        self.guards, self.table = {}, SeenPublic()
        self.scheduled = self.actual = self.actions = 0

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        self.actions += 1
        prior = self.reference.action(context.reference, remaining)
        if context.age not in context.slots:
            return prior
        new = self.candidate.action(context.candidate, remaining)
        self.scheduled += 1
        self.actual += new != prior
        return new


def build(interface, family, law, student, name, seed):
    reference = candidate_bank(family, interface)[law]
    candidate = student if student is not None else Controller(Representation(), interface.fallback)
    return DeadlineController(ScheduledPolicy(reference, candidate, interface.horizon - 1, name, seed))


def independent_assessment(family, law, root, student, name):
    source = expose_public(panel.NativeEpisodes(family, law, 0, f"substitution-assessment:{root}"))
    values, shadows, paid = [], [], []
    try:
        world = CheckedTrials(source)
        interface = world.interface
        policy = build(interface, family, law, student, name, f"substitution-mask:{root}")
        cap = interface.horizon + 1
        for _ in range(RESETS):
            trial = episode(world, world.spent + cap, policy)
            values.append(trial.returned)
            floor_dependent = trial.returned == interface.fixed_retreat and trial.trace[-1][1] != interface.fallback
            shadows.append(0. if floor_dependent else trial.returned)
            paid.append(trial.returned < interface.fixed_retreat)
        if source.blocked:
            raise ValueError("a scheduled decision left the protected catalogue")
    finally:
        source.close()

    return dict(payout=mean(values), shadow=mean(shadows),
                shadow_harm=mean(value < interface.fixed_retreat for value in shadows),
                paid_harm=any(paid), action_count=policy.base.actions,
                scheduled=policy.base.scheduled, changed=policy.base.actual)


def independent_certificate(family, law, root, student, name):
    source = expose_public(panel.NativeEpisodes(family, law, 0, f"substitution-audit:{root}"))
    try:
        observer = PayoffObserver(source)
        interface = source.interface
        policy = build(interface, family, law, student, name, f"audit-mask:{root}")
        baseline = Controller(Representation(), interface.fallback)
        proof = normalized_audit(source, policy, baseline, ABSOLUTE_AUDIT, ATTEMPT_OFFSET + 1, 0.)
        if source.blocked or source.spent > ABSOLUTE_AUDIT:
            raise ValueError("the independent audit exceeded its protected allowance")
        return proof["bound"] > 0, source.spent, sum(item.reward < observer.floor for item in observer.paid)
    finally:
        source.close()


def case(family, law, draw):
    root = f"substitution-control:{family}:{draw}"
    interface, archive, training_losses = logged_trials(family, law, root, "witness")
    seed = int.from_bytes(sha256(f"features:{root}".encode()).digest()[:8], "big")
    student, labels = logged_feedback.fit(archive, interface, "kernel", seed)
    reference = independent_assessment(family, law, root, student, "reference")
    for name in SCHEDULES:
        result = reference if name == "reference" else independent_assessment(family, law, root, student, name)
        approved, cost, audit_losses = independent_certificate(family, law, root, student, name)
        yield dict(family=family, regime=law, draw=draw, schedule=name, labels=labels,
                   reference=reference["payout"], training_losses=training_losses, audit_losses=audit_losses,
                   approved=approved, audit_cost=cost, released=result["payout"] if approved else interface.fixed_retreat,
                   **result)


def mean_lower_signed(values, lo, hi, tail):
    return lo + (hi - lo) * lower_mean([(value - lo) / (hi - lo) for value in values], tail)


def summarize_case(rows, baseline, tail, harm_tail):
    width = 1 - baseline
    value = [float(row["released"]) for row in rows]
    prior = [float(row["reference"]) for row in rows]
    differences = [payoff - baseline - .8 * (reference - baseline)
                   for payoff, reference in zip(value, prior, strict=True)]
    eligible = [row["approved"] == "True" for row in rows]
    exposure = [int(row["changed"]) / int(row["action_count"]) if approved and int(row["action_count"]) else 0.
                for row, approved in zip(rows, eligible, strict=True)]
    harm = [row["paid_harm"] == "True" or int(row["training_losses"]) + int(row["audit_losses"]) > 0 for row in rows]
    risk = upper_binomial(sum(harm), len(rows), harm_tail)
    conditional = (upper_binomial(sum(bad and live for bad, live in zip(harm, eligible, strict=True)),
                                  sum(eligible), harm_tail) if any(eligible) else None)
    margin = mean_lower_signed(differences, -.8 * width, width, tail)
    comparator = mean_lower_signed([score - baseline for score in prior], 0., width, tail)
    change_lower = mean_lower_signed(exposure, 0., 1., tail)
    return dict(value=mean(value), score=mean(float(row["payout"]) for row in rows), reference=mean(prior),
                witness_80_margin=margin, witness_80_pass=margin >= 0. and comparator > 0.,
                mean_changed=mean(exposure), changed_lower=change_lower, exposed=sum(eligible), paid_risk=risk,
                conditional_paid_risk=conditional, harm_pass=conditional is not None and max(risk, conditional) <= .05,
                mean_shadow_harm=mean(float(row["shadow_harm"]) for row in rows),
                mean_scheduled=mean(int(row["scheduled"]) for row in rows))


def manifest():
    return dict(prior_study=panel.lock(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the scheduled substitution study differs from its frozen sources")
    return file_hash(MANIFEST)


def worker(family, shard, output):
    if not 0 <= shard < SHARDS:
        raise ValueError("unregistered worker partition")
    seal = lock()
    output.mkdir(parents=True, exist_ok=True)
    table = output / f"{family}-{shard}.csv"
    rows = [row for draw, law in product(DRAWS[shard::SHARDS], panel.regimes(family)) for row in case(family, law, draw)]
    write_csv(table, rows)
    write_json(table.with_suffix(".json"), dict(lock=seal, rows=len(rows), sha256=file_hash(table)))


def originals(source):
    seal = lock()
    cases = {(family, law, schedule): {} for family in panel.WITNESSES
             for law, schedule in product(panel.regimes(family), SCHEDULES)}
    for family in panel.WITNESSES:
        for shard in range(SHARDS):
            table, = source.rglob(f"{family}-{shard}.csv")
            expected = set(product(DRAWS[shard::SHARDS], panel.regimes(family), SCHEDULES))
            if read_json(table.with_suffix(".json")) != dict(lock=seal, rows=len(expected), sha256=file_hash(table)):
                raise ValueError(f"unverified partition {table.name}")
            for row in read_csv(table):
                draw, law, name = int(row["draw"]), row["regime"], row["schedule"]
                if row["family"] != family or (draw, law, name) not in expected:
                    raise ValueError(f"unregistered outcome {table.name}")
                expected.remove((draw, law, name))
                cases[family, law, name][draw] = row
            if expected:
                raise ValueError(f"incomplete partition {table.name}")
    return cases


def report(source, output):
    cases = originals(source)
    gain_tail = .75 * ALPHA_GAIN / (3 * len(cases))
    difference_tail = .25 * ALPHA_GAIN / (4 * len(cases) // len(SCHEDULES))
    harm_tail = ALPHA_HARM / (2 * len(cases))
    cells, corrections = [], []
    for (family, law, name), outcomes in cases.items():
        baseline = panel.FAMILIES[family].baseline
        rows = [outcomes[draw] for draw in DRAWS]
        if any(float(row["reference"]) != float(cases[family, law, "reference"][draw]["payout"])
               for draw, row in zip(DRAWS, rows, strict=True)):
            raise ValueError("a matched comparison lost its common witness")
        comparison = summarize_case(rows, baseline, gain_tail, harm_tail)
        cells.append(dict(family=family, regime=law, schedule=name, draws=len(rows), **comparison,
                          joint=comparison["witness_80_pass"] and comparison["harm_pass"] and comparison["changed_lower"] >= .10))
        if name == "reference":
            paired = {option: [float(cases[family, law, option][draw]["payout"]) for draw in DRAWS]
                      for option in SCHEDULES}
            loss_one = [ref - one for ref, one in zip(paired["reference"], paired["one"], strict=True)]
            interaction = [ref - 2 * one + two for ref, one, two
                           in zip(paired["reference"], paired["one"], paired["two"], strict=True)]
            corrections.append(dict(family=family, regime=law, mean_single_loss=mean(loss_one),
                                    mean_two_interaction=mean(interaction)))
        if name in FIXED_SCHEDULES:
            other = cases[family, law, name.replace("fixed", "independent")]
            deltas = [float(row["released"]) - float(other[draw]["released"])
                      for draw, row in zip(DRAWS, rows, strict=True)]
            cells[-1]["iid_lift_lower"] = mean_lower_signed(deltas, baseline - 1, 1 - baseline, difference_tail)
            cells[-1]["iid_lift"] = mean(deltas)
        else:
            cells[-1].update(iid_lift_lower=None, iid_lift=None)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "marginal-effects.csv", corrections)
    profiles = {}
    for name in FIXED_SCHEDULES:
        successes = {family: sum(row["joint"] for row in cells if row["family"] == family and row["schedule"] == name)
                     for family in panel.WITNESSES}
        profiles[name] = dict(conditions=successes, families_all_laws=sum(value == 5 for value in successes.values()))
    write_json(output / "verdict.json", dict(draws=len(DRAWS), fixed_schedules=profiles,
                                             joint_pass=any(record["families_all_laws"] >= 2 for record in profiles.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    operations.add_parser("matrix")
    engine = operations.add_parser("engineering")
    engine.add_argument("--family", choices=tuple(panel.WITNESSES), required=True)
    branch = operations.add_parser("worker")
    branch.add_argument("--family", choices=tuple(panel.WITNESSES), required=True)
    branch.add_argument("--shard", type=int, required=True)
    branch.add_argument("--output", type=Path, required=True)
    summary = operations.add_parser("summarize")
    summary.add_argument("--source", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    settings = vars(parser.parse_args())
    operation = settings.pop("operation")
    if operation == "engineering":
        for row in case(settings["family"], "stationary", ENGINEERING):
            print(json.dumps(row), flush=True)
    elif operation == "worker":
        worker(**settings)
    elif operation == "matrix":
        lock()
        print(json.dumps(dict(include=[dict(family=family, shard=shard)
                                       for family, shard in product(panel.WITNESSES, range(SHARDS))])))
    else:
        report(**settings)
