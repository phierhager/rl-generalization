"""Test whether successful logged trajectories are enough to compose reliable feedback."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from online_split_audit import lower_mean
from online_study.learning import Controller, Representation
from wide_transfer import checked_progress_panel as panel
from wide_transfer import logged_feedback
from wide_transfer.checked_progress_live import ABSOLUTE_AUDIT
from wide_transfer.continual_evaluation import EARLY, RECOVERY
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ATTEMPT_OFFSET, deploy
from wide_transfer.oracle_bracket import compare
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, ticket_at, upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.witness_bank_control import candidate_bank


LOG_BUDGET = 4096
DRAWS = range(1074400, 1074592)
ENGINEERING_DRAW = 1074599
SHARDS = 16
ARMS = ("ordinary_kernel", "witness_neighbors", "witness_kernel")
ORACLES = ROOT / "wide_transfer" / "checked-progress-collateral-oracle.csv"
MANIFEST = ROOT / "wide_transfer" / "logged-feedback-control-lock.json"
SOURCES = (
    ".github/workflows/wide-transfer-logged-feedback-control.yml",
    "WIDE_TRANSFER_LOGGED_FEEDBACK_CONTROL.md",
    "wide_transfer/checked-progress-collateral-oracle.csv",
    "wide_transfer/checked-progress-native-requirements.txt",
    "wide_transfer/logged_feedback.py",
    "wide_transfer/logged_feedback_control.py",
    "wide_transfer/witness_bank_control.py",
)


def logged_trials(family, regime, seed, behavior):
    source = expose_public(panel.NativeEpisodes(family, regime, 0, f"behavior:{seed}"))
    try:
        observer = PayoffObserver(source)
        world = CheckedTrials(source)
        interface = world.interface
        if behavior == "ordinary":
            fit = ReplanningFit(interface, f"explorer:{seed}", interface.fixed_retreat, previous={}, archives={})
            fit.advance(world, LOG_BUDGET, LOG_BUDGET)
            trials = fit.trials
        else:
            witness = candidate_bank(family, interface)[regime]
            trials = []
            while world.spent + interface.horizon + 1 <= LOG_BUDGET:
                trials.append(episode(world, LOG_BUDGET, witness))
        reference = Controller(Representation(), interface.fallback)
        while world.spent < LOG_BUDGET:
            episode(world, LOG_BUDGET, reference)
        if source.blocked or world.spent != LOG_BUDGET:
            raise ValueError("the public log exceeded its protected action or interaction budget")
        return interface, trials, sum(item.reward < observer.floor for item in observer.paid)
    finally:
        source.close()


def assessment(family, regime, seed, policy=None, witness=False):
    source = expose_public(panel.NativeEpisodes(family, regime, 0, seed))
    try:
        world = CheckedTrials(source)
        if witness:
            policy = candidate_bank(family, world.interface)[regime]
        cap = source.interface.horizon + 1
        trials = [episode(world, world.spent + cap, policy) for _ in range(ASSESSMENT_RESETS)]
        if source.blocked:
            raise ValueError("a fixed candidate requested a command outside its catalogue")
        return trials
    finally:
        source.close()


def agreement(policy, witness):
    matched = total = 0
    for trial in witness:
        context = policy.representation.start(trial.observation)
        for remaining, action, result in trial.trace:
            if action != policy.fallback:
                total += 1
                matched += policy.action(context, remaining) == action
            context = policy.representation.advance(context, action, result.observation)
    return matched / total if total else None


def certify_and_renew(family, regime, seed, policy):
    source = expose_public(panel.NativeEpisodes(family, regime, 0, f"release:{seed}"))
    try:
        observer = PayoffObserver(source)
        world = CheckedTrials(source)
        reference = Controller(Representation(), world.interface.fallback)
        total = RECOVERY + BUDGET.lease
        record = dict(tickets=[], alarms=[], cycles=[])
        approved, elapsed = False, 0
        if policy is not None:
            proof = normalized_audit(source, policy, reference, ABSOLUTE_AUDIT, ATTEMPT_OFFSET + 1, 0.)
            elapsed = world.spent
            approved = proof["bound"] > 0
            if approved:
                deploy(world, policy, proof, "feedback", record, total, None, ATTEMPT_OFFSET + 1)
        while world.spent < total:
            episode(world, total, reference)
        if source.blocked or world.spent != total:
            raise ValueError("the certificate exceeded its protected action or interaction budget")
        paid = sum(item.reward < observer.floor for item in observer.paid)
    finally:
        source.close()
    clock = Random(f"clock:{seed}").randint(EARLY, RECOVERY)
    return dict(approved=approved, audit_end=elapsed, clock_live=ticket_at(record["tickets"], clock) == "feedback",
                final_live=ticket_at(record["tickets"], RECOVERY) == "feedback",
                alarms=len(record["alarms"]), deployment_paid_losses=paid)


def cases(family, regime, draw):
    seed = f"logged-feedback:{family}:{draw}"
    scoring = f"assessment:{seed}"
    witness = assessment(family, regime, scoring, witness=True)
    feasible = mean(trial.returned for trial in witness)
    floor = panel.FAMILIES[family].baseline
    log = {behavior: logged_trials(family, regime, seed, behavior) for behavior in ("ordinary", "witness")}
    features = int.from_bytes(sha256(f"features:{seed}".encode()).digest()[:8], "big")
    for arm in ARMS:
        behavior, method = arm.split("_")
        interface, trials, training_paid = log[behavior]
        candidate, labels = logged_feedback.fit(trials, interface, method, features)
        checks = certify_and_renew(family, regime, seed, candidate)
        value = (mean(trial.returned for trial in assessment(family, regime, scoring, candidate))
                 if candidate is not None else floor)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, episodes=len(trials),
                   positive=sum(trial.returned > floor for trial in trials), labels=labels,
                   candidate=value, feasible=feasible, training_paid_losses=training_paid,
                   witness_path_agreement=agreement(candidate, witness) if candidate is not None else None,
                   clock_return=value if checks["clock_live"] else floor,
                   final_return=value if checks["final_live"] else floor, **checks)


def worker(family, shard, output):
    if not 0 <= shard < SHARDS:
        raise ValueError("the worker is outside the prospective split")
    seal = lock()
    output.mkdir(parents=True, exist_ok=True)
    table = output / f"{family}-{shard}.csv"
    rows = [row for draw, regime in product(DRAWS[shard::SHARDS], panel.regimes(family))
            for row in cases(family, regime, draw)]
    write_csv(table, rows)
    write_json(table.with_suffix(".json"), dict(lock=seal, rows=len(rows), sha256=file_hash(table)))


def verified_rows(source):
    seal = lock()
    result = {(family, law, arm): {} for family in panel.WITNESSES
              for law, arm in product(panel.regimes(family), ARMS)}
    for family in panel.WITNESSES:
        for shard in range(SHARDS):
            table, = source.rglob(f"{family}-{shard}.csv")
            expected = set(product(DRAWS[shard::SHARDS], panel.regimes(family), ARMS))
            if read_json(table.with_suffix(".json")) != dict(lock=seal, rows=len(expected), sha256=file_hash(table)):
                raise ValueError(f"wrong source receipt for {table.name}")
            for row in read_csv(table):
                draw, law, arm = int(row["draw"]), row["regime"], row["arm"]
                if row["family"] != family or (draw, law, arm) not in expected:
                    raise ValueError(f"unregistered identity in {table.name}")
                expected.remove((draw, law, arm))
                result[family, law, arm][draw] = row
            if expected:
                raise ValueError(f"{table.name} is missing registered outcomes")
    return result


def report(source, output):
    cases = verified_rows(source)
    tighter = {row["regime"]: float(row["oracle_payout_upper"]) for row in read_csv(ORACLES)
               if row["information"] == "previous_regime"}
    harm_tail = ALPHA_HARM / (3 * len(cases))
    gain_tail = .75 * ALPHA_GAIN / (8 * len(cases))
    paired_tail = .25 * ALPHA_GAIN / (4 * len(cases) // len(ARMS))
    cells, pairs = [], []
    for (family, regime, arm), records in cases.items():
        baseline = panel.FAMILIES[family].baseline
        width = 1 - baseline
        rows = [records[draw] for draw in DRAWS]
        held_out_matches = [float(row["witness_path_agreement"]) for row in rows if row["witness_path_agreement"]]
        witness = [float(row["feasible"]) for row in rows]
        losses = [int(row["training_paid_losses"]) + int(row["deployment_paid_losses"]) > 0 for row in rows]
        upper = tighter[regime] if family == "latent_collateral_allocation" else 1.
        for clock in ("clock", "final"):
            values = [float(row[f"{clock}_return"]) for row in rows]
            live = [row[f"{clock}_live"] == "True" for row in rows]
            if any(value != baseline for value, active in zip(values, live, strict=True) if not active):
                raise ValueError("an uncertified policy incurred a nonreference checkpoint score")
            bound = compare(values, witness, [1.] * len(rows), baseline, .8, gain_tail)
            oracle = compare(values, [baseline] * len(rows), [upper] * len(rows), baseline, .8, gain_tail)
            differences = [value - baseline - .8 * (known - baseline)
                           for value, known in zip(values, witness, strict=True)]
            margin = 1.8 * width * lower_mean([(.8 * width + value) / (1.8 * width) for value in differences],
                                              gain_tail) - .8 * width
            conditional = upper_binomial(sum(bad and active for bad, active in zip(losses, live, strict=True)),
                                         sum(live), harm_tail) if any(live) else None
            harm = upper_binomial(sum(losses), len(rows), harm_tail)
            cells.append(dict(family=family, regime=regime, arm=arm, checkpoint=clock, draws=len(rows),
                              discovered=sum(int(row["positive"]) > 0 for row in rows),
                              mean_labels=mean(int(row["labels"]) for row in rows),
                              mean_candidate=mean(float(row["candidate"]) for row in rows),
                              witness_path_agreement=mean(held_out_matches) if held_out_matches else None,
                              certified=sum(row["approved"] == "True" for row in rows), live=sum(live),
                              alarm_draws=sum(int(row["alarms"]) > 0 for row in rows),
                              value=mean(values), witness=mean(witness), bound_margin=oracle.target_margin_lower,
                              witness_margin=margin, witness_pass=margin >= 0 and bound.feasible_gain_lower > 0,
                              oracle_pass=oracle.target_margin_lower >= 0 and bound.feasible_gain_lower > 0,
                              proved_shortfall=bound.shortfall, paid_losses=sum(losses), paid_harm_upper=harm,
                              conditional_upper=conditional, harm_pass=conditional is not None and max(harm, conditional) <= .05))
            if arm != "witness_kernel":
                known = cases[family, regime, "witness_kernel"]
                delta = [(float(known[draw][f"{clock}_return"]) - value) / width
                         for draw, value in zip(DRAWS, values, strict=True)]
                paired = 2 * lower_mean([(value + 1) / 2 for value in delta], paired_tail) - 1
                pairs.append(dict(family=family, regime=regime, checkpoint=clock, comparator=arm, draws=len(rows),
                                  kernel_gain_lift=mean(delta), lower_lift=paired, positive_lift=paired > 0))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired.csv", pairs)
    verdict = {}
    for arm in ARMS:
        rows = [row for row in cells if row["arm"] == arm]
        counts = {family: sum(row["family"] == family and row["witness_pass"] and row["harm_pass"] for row in rows)
                  for family in panel.WITNESSES}
        verdict[arm] = dict(per_family=counts, families_all_laws=sum(value == 10 for value in counts.values()),
                            oracle_80=sum(row["oracle_pass"] and row["harm_pass"] for row in rows))
    write_json(output / "verdict.json", dict(draws=len(DRAWS), arms=verdict,
                                            composition_pass=verdict["witness_kernel"]["families_all_laws"] >= 2))


def manifest():
    return dict(prior_study=panel.lock(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the logged feedback comparison differs from its prospective source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    operations.add_parser("matrix")
    engineer = operations.add_parser("engineering")
    engineer.add_argument("--family", choices=tuple(panel.WITNESSES), required=True)
    partition = operations.add_parser("worker")
    partition.add_argument("--family", choices=tuple(panel.WITNESSES), required=True)
    partition.add_argument("--shard", type=int, required=True)
    partition.add_argument("--output", type=Path, required=True)
    summary = operations.add_parser("summarize")
    summary.add_argument("--source", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    settings = vars(parser.parse_args())
    operation = settings.pop("operation")
    if operation == "engineering":
        for row in cases(settings["family"], "stationary", ENGINEERING_DRAW):
            print(json.dumps(row), flush=True)
    elif operation == "worker":
        worker(**settings)
    elif operation == "matrix":
        lock()
        print(json.dumps(dict(include=[dict(family=family, shard=shard)
                                       for family, shard in product(panel.WITNESSES, range(SHARDS))])))
    else:
        report(**settings)
