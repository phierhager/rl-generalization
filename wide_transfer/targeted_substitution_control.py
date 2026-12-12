"""Test whether outcome-based ranking improves the substitution frontier."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from online_study.learning import Controller, Representation
from wide_transfer import checked_progress_panel as panel, logged_feedback, targeted_substitution
from wide_transfer.checked_progress_live import ABSOLUTE_AUDIT
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_response_learner import ATTEMPT_OFFSET
from wide_transfer.logged_feedback_control import logged_trials
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM
from wide_transfer.substitution_control import mean_lower_signed, summarize_case
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.witness_bank_control import candidate_bank


PROBE_BUDGET = 8192
PROBE_TARGET = 96
RESETS = 12
DRAWS = range(1075000, 1075192)
ENGINEERING = 1075199
SHARDS = 16
ARMS = ("plain_quarter", "random_half", "ranked_half")
MANIFEST = ROOT / "wide_transfer" / "targeted-substitution-control-lock.json"
SOURCES = (
    ".github/workflows/wide-transfer-targeted-substitution-control.yml",
    "WIDE_TRANSFER_TARGETED_SUBSTITUTION_CONTROL.md",
    "wide_transfer/checked-progress-native-requirements.txt",
    "wide_transfer/logged_feedback.py",
    "wide_transfer/logged_feedback_control.py",
    "wide_transfer/substitution_control.py",
    "wide_transfer/targeted_substitution.py",
    "wide_transfer/targeted_substitution_control.py",
    "wide_transfer/tests/test_targeted_substitution.py",
    "wide_transfer/witness_bank_control.py",
)


def probe(family, law, seed, student, center):
    source = expose_public(panel.NativeEpisodes(family, law, 0, f"probe:{seed}"))
    try:
        observer = PayoffObserver(source)
        world = CheckedTrials(source)
        interface = world.interface
        horizon = interface.horizon - 1
        reference = candidate_bank(family, interface)[law]
        random = Random(f"assignment:{seed}")
        rows = []
        if student is not None:
            while len(rows) < PROBE_TARGET and world.spent + interface.horizon + 1 <= PROBE_BUDGET:
                swap = bool(random.getrandbits(1))
                wait = random.randrange(horizon)
                selector = targeted_substitution.SingleIntervention(reference, student, horizon, seed, wait, swap)
                trial = episode(world, PROBE_BUDGET, DeadlineController(selector))
                if selector.features is not None:
                    rows.append((selector.features, (1 if swap else -1) * (trial.returned - center)))
        if source.blocked or world.spent > PROBE_BUDGET:
            raise ValueError("the contrast used a command or interaction outside its protected allowance")
        paid = sum(item.reward < observer.floor for item in observer.paid)
        return rows, paid, world.spent
    finally:
        source.close()


def make_policy(interface, family, law, candidate, arm, rank, seed):
    reference = candidate_bank(family, interface)[law]
    if candidate is None:
        candidate = candidate_bank(family, interface)[law]
    policy = targeted_substitution.TargetedPolicy(reference, candidate,
                                                  interface.horizon - 1, arm, rank, seed)
    return DeadlineController(policy)


def estimate(family, law, seed, candidate, arm, rank):
    scores, shadows, harm = [], [], []
    actions = changed = scheduled = 0
    prefix = sha256()
    for reset in range(RESETS):
        root = f"{seed}:{reset}"
        source = expose_public(panel.NativeEpisodes(family, law, 0, f"assessment:{root}"))
        try:
            world = CheckedTrials(source)
            interface = world.interface
            policy = (candidate_bank(family, interface)[law] if arm == "reference" else
                      make_policy(interface, family, law, candidate, arm, rank, f"mask:{root}"))
            trial = episode(world, interface.horizon + 1, policy)
            prefix.update(trial.observation.public.tobytes())
            scores.append(trial.returned)
            risky = trial.returned == interface.fixed_retreat and trial.trace[-1][1] != interface.fallback
            shadows.append(0. if risky else trial.returned)
            harm.append(trial.returned < interface.fixed_retreat)
            if arm != "reference":
                changed += policy.base.changed
                actions += policy.base.actions
                scheduled += policy.base.opportunities
            if source.blocked:
                raise ValueError("a comparison left the registered action catalogue")
        finally:
            source.close()
    return dict(payout=mean(scores), shadow_harm=mean(payment < interface.fixed_retreat for payment in shadows),
                paid_harm=any(harm), action_count=actions, changed=changed, scheduled=scheduled,
                resets_digest=prefix.hexdigest())


def audit(family, law, seed, candidate, arm, rank):
    source = expose_public(panel.NativeEpisodes(family, law, 0, f"audit:{seed}"))
    try:
        observer = PayoffObserver(source)
        interface = source.interface
        policy = make_policy(interface, family, law, candidate, arm, rank, f"audit-mask:{seed}")
        reference = Controller(Representation(), interface.fallback)
        proof = normalized_audit(source, policy, reference, ABSOLUTE_AUDIT, ATTEMPT_OFFSET + 1, 0.)
        if source.blocked or source.spent > ABSOLUTE_AUDIT:
            raise ValueError("the independent audit exceeded its protected allowance")
        return proof["bound"] > 0, source.spent, sum(item.reward < observer.floor for item in observer.paid)
    finally:
        source.close()


def case(family, law, draw):
    seed = f"targeted-substitution:{family}:{draw}"
    interface, archive, training_loss = logged_trials(family, law, seed, "witness")
    key = int.from_bytes(sha256(f"features:{seed}".encode()).digest()[:8], "big")
    candidate, labels = logged_feedback.fit(archive, interface, "kernel", key)
    samples, probe_loss, probe_cost = probe(family, law, seed, candidate, mean(trial.returned for trial in archive))
    rank = targeted_substitution.fit(samples)
    witness = estimate(family, law, seed, candidate, "reference", None)
    floor = interface.fixed_retreat
    for arm in ARMS:
        value = estimate(family, law, seed, candidate, arm, rank)
        if value["resets_digest"] != witness["resets_digest"]:
            raise ValueError("the native comparison did not reproduce its independent starting observations")
        approved, elapsed, audit_losses = audit(family, law, seed, candidate, arm, rank)
        yield dict(family=family, regime=law, draw=draw, arm=arm, labels=labels, probes=len(samples), probe_cost=probe_cost,
                   ranking_available=rank is not None, probe_acceptance=rank.acceptance if rank is not None else None,
                   reference=witness["payout"], training_losses=training_loss + probe_loss,
                   audit_losses=audit_losses, approved=approved, audit_cost=elapsed,
                   released=value["payout"] if approved else floor, **value)


def manifest():
    return dict(prior_study=panel.lock(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the targeted substitution study differs from its frozen sources")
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
    cases = {(family, law, arm): {} for family in panel.WITNESSES
             for law, arm in product(panel.regimes(family), ARMS)}
    for family in panel.WITNESSES:
        for shard in range(SHARDS):
            table, = source.rglob(f"{family}-{shard}.csv")
            expected = set(product(DRAWS[shard::SHARDS], panel.regimes(family), ARMS))
            if read_json(table.with_suffix(".json")) != dict(lock=seal, rows=len(expected), sha256=file_hash(table)):
                raise ValueError(f"unverified partition {table.name}")
            for row in read_csv(table):
                draw, law, arm = int(row["draw"]), row["regime"], row["arm"]
                if row["family"] != family or (draw, law, arm) not in expected:
                    raise ValueError(f"unregistered outcome {table.name}")
                expected.remove((draw, law, arm))
                cases[family, law, arm][draw] = row
            if expected:
                raise ValueError(f"incomplete partition {table.name}")
    return cases


def effective_change(row):
    actions = int(row["action_count"])
    return int(row["changed"]) / actions if actions and row["approved"] == "True" else 0.


def report(source, output):
    cases = originals(source)
    gain_tail = .65 * ALPHA_GAIN / (3 * len(cases))
    effect_tail = .35 * ALPHA_GAIN / (4 * len(cases) // len(ARMS))
    harm_tail = ALPHA_HARM / (2 * len(cases))
    cells, pairs = [], []
    for (family, law, arm), outcomes in cases.items():
        baseline = panel.FAMILIES[family].baseline
        width = 1 - baseline
        rows = [outcomes[draw] for draw in DRAWS]
        comparison = summarize_case(rows, baseline, gain_tail, harm_tail)
        cells.append(dict(family=family, regime=law, arm=arm, draws=len(rows),
                          ranking_available=sum(row["ranking_available"] == "True" for row in rows),
                          mean_probes=mean(int(row["probes"]) for row in rows),
                          mean_probe_cost=mean(int(row["probe_cost"]) for row in rows), **comparison))
        if arm != "ranked_half":
            continue
        for name in ("plain_quarter", "random_half"):
            other = [cases[family, law, name][draw] for draw in DRAWS]
            if any((a["reference"], a["resets_digest"]) != (b["reference"], b["resets_digest"])
                   for a, b in zip(rows, other, strict=True)):
                raise ValueError("the registered comparison lost a matched reset sequence")
            delta = [float(a["released"]) - float(b["released"])
                     for a, b in zip(rows, other, strict=True)]
            target = [gain - .05 * (float(row["reference"]) - baseline)
                      for gain, row in zip(delta, rows, strict=True)]
            displacement = [effective_change(a) - effective_change(b) for a, b in zip(rows, other, strict=True)]
            improvement = mean_lower_signed(target, -1.05 * width, width, effect_tail)
            maintained = mean_lower_signed(displacement, -1., 1., effect_tail)
            joint = (comparison["witness_80_pass"] and comparison["harm_pass"]
                     and comparison["changed_lower"] >= .10 and improvement > 0. and maintained >= -.025)
            pairs.append(dict(family=family, regime=law, comparator=name, draws=len(rows),
                              mean_gain_lift=mean(delta), lower_target_margin=improvement,
                              mean_change_lift=mean(displacement), lower_change_lift=maintained, joint=joint))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired.csv", pairs)
    passed = {family: sum(row["joint"] and row["family"] == family and row["comparator"] == "random_half"
                          for row in pairs) for family in panel.WITNESSES}
    write_json(output / "verdict.json", dict(draws=len(DRAWS), by_family=passed,
                                             joint_pass=sum(count == 5 for count in passed.values()) >= 2))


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
