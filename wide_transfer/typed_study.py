"""Score the typed learner on the third preregistered external panel."""

import argparse
from functools import cache
from math import log
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_split_audit import log_evidence
from online_study.__main__ import compressed_records, read_records
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET, run as budget_matched
from wide_transfer.evidence_study import RECOVERY, SHORT, MEDIUM, summarize_cell
from wide_transfer.panel import FALLBACK
from wide_transfer.study import ALPHA_EVALUATOR, exposures, optional_mean, stage, ticket_at
from wide_transfer.typed_learner import run
from wide_transfer.typed_panel import FAMILIES, REGIMES, TypedEpisodes, exact_value, oracle
from wide_transfer.typed_portfolio import restore
from wide_transfer.verify import ROOT
from wide_transfer.verify_typed import verify_typed


DRAW_BASE = 660000
DRAWS = 256
SMOKE_DRAW = 670000
SHARDS = 12
CELLS = len(FAMILIES) * len(REGIMES)


def only_retreat(record):
    if "feedback" in record:
        return False
    own = all(action == FALLBACK for _, changes in record["rows"] for _, action in changes)
    return own and ("compact" not in record or only_retreat(record["compact"]))


def score(family, regime, seed, record, offset=0, tail=None):
    spec = FAMILIES[family]
    if only_retreat(record):
        return dict(value=spec.baseline, rank=spec.baseline, validation=spec.baseline, risk="safe", scores=[])
    controller = restore(record, spec.horizon)
    if spec.exact:
        value = exact_value(controller, family, regime, offset)
        risk = "unresolved" if value is None else "harm" if value < spec.baseline - 1e-12 else "safe"
        return dict(value=value, rank=value, validation=value, risk=risk, scores=[])

    environment = TypedEpisodes(family, regime, offset, f"evaluation:{seed}:{offset}")
    maximum = 256 if tail else 32
    visits, risk = [], "unresolved"
    try:
        for _ in range(512 if offset else maximum):
            environment.spent = 0
            trial = episode(environment, spec.horizon + 1, controller)
            if offset and len(trial.trace) < offset:
                continue
            visits.append(trial.returned)
            if tail and len(visits) >= 32 and len(visits) % 16 == 0:
                if log_evidence(visits, spec.baseline) > -log(tail):
                    risk = "safe"
                elif log_evidence([1 - value for value in visits], 1 - spec.baseline) > -log(tail):
                    risk = "harm"
            if len(visits) == maximum or risk != "unresolved":
                break
    finally:
        environment.close()
    fixed = visits[:32]
    return dict(value=optional_mean(fixed), rank=optional_mean(fixed[:16]),
                validation=optional_mean(fixed[16:]), risk=risk, scores=visits)


def matched_baseline(family, seed):
    env = TypedEpisodes(family, "stationary", 0, f"training:{seed}")
    try:
        record = budget_matched(env, f"learner:{seed}", BUDGET.initial + env.interface.horizon + 1)
    finally:
        env.close()
    policy = record["initial"]
    value = FAMILIES[family].baseline if policy is None else score(family, "stationary", seed, record["records"][policy])["value"]
    return dict(value=value, certified=policy is not None)


def case(family, regime, draw):
    seed = f"wide-transfer-typed:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(17409, 19455)
    cutoff = switch + RECOVERY
    env = TypedEpisodes(family, regime, switch, f"training:{seed}")
    try:
        learner = run(env, f"learner:{seed}", cutoff + BUDGET.lease)
        mixed = env.mixed_start
    finally:
        env.close()
    if learner["blocked"] or learner["spent"] != cutoff + BUDGET.lease:
        raise ValueError("the learner violated its action envelope or interaction budget")

    tickets, cycles = learner["tickets"], learner["cycles"]
    exposed = exposures(tickets, learner["initial"], regime, switch, cutoff, mixed)
    tails = {test: ALPHA_EVALUATOR / (2 * CELLS * DRAWS * index * (index + 1))
             for index, test in enumerate(sorted(exposed), 1)}

    @cache
    def value(key):
        policy, mode, offset = key
        if policy is None:
            return dict(value=FAMILIES[family].baseline, risk="safe")
        return score(family, mode, seed, learner["records"][policy], offset, tails.get(key))

    snapshots = [("initial", learner["initial"], "stationary")]
    snapshots.extend((str(delay), ticket_at(tickets, switch + delay), regime) for delay in (SHORT, MEDIUM, RECOVERY))
    assessment = {name: dict(policy=key, value=value((key, mode, 0))["value"]) for name, key, mode in snapshots}
    repair = next((cycle for cycle in cycles if "bank" in cycle and switch <= cycle["start"] <= cycle["finish"]
                  <= cutoff), None)
    stale = next((ticket for ticket in tickets if ticket["start"] < switch < ticket["end"]), None)
    alarm = next((alarm for alarm in learner["alarms"] if switch < alarm["time"] <= switch + SHORT
                  and alarm["stage"] != "audit"), None)
    fresh = [cycle for cycle in cycles if "bank" in cycle and switch <= cycle["start"] <= cycle["finish"] <= cutoff
             and cycle["proof"]["bound"] > 0]
    recertified = bool(stale and alarm and any(cycle["start"] >= alarm["time"] for cycle in fresh))
    mechanism = dict(initial=stage(cycles[0], value, "stationary"), repair=stage(repair, value, regime),
                     exposure=bool(exposed), overlap=stale is not None,
                     stale_interactions=stale["end"] - switch if stale else None,
                     mixed=any(offset > 0 for _, _, offset in exposed),
                     alarm=alarm, fresh=len(fresh), recertified=recertified,
                     fit_interactions=sum(cycle.get("fit_interactions", 0) for cycle in cycles if cycle["finish"] <= cutoff),
                     futile=sum(cycle["proof"]["reason"] == "futility" for cycle in cycles if cycle["finish"] <= cutoff),
                     no_proposal=sum(cycle["proof"]["reason"] == "no_candidate" for cycle in cycles
                                     if cycle["finish"] <= cutoff),
                     risks=[dict(policy=test[0], regime=test[1], offset=test[2], tail=tails[test], **value(test))
                            for test in sorted(exposed)])
    upper, kind = oracle(family, regime)
    return dict(family=family, regime=regime, draw=draw, switch=switch, cutoff=cutoff, oracle=upper,
                oracle_kind=kind, baseline=FAMILIES[family].baseline, assessment=assessment,
                mechanism=mechanism, learner=learner,
                fixed=matched_baseline(family, seed) if regime == "stationary" else None)


def lock():
    verify_typed()
    manifest = ROOT / "wide_transfer" / "typed-panel-lock.json"
    for path, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"third-cycle panel source changed: {path}")
    return file_hash(manifest)


def generate(family, shard, output, smoke):
    digest = lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    draws = [SMOKE_DRAW] if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    with compressed_records(path) as write:
        for draw in draws:
            for regime in REGIMES:
                write(case(family, regime, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=digest, rows=len(draws) * len(REGIMES)))


def summarize(directory, output):
    digest = lock()
    groups = {(family, regime): [] for family in FAMILIES for regime in REGIMES}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        manifest = read_json(path.with_suffix(".json"))
        records = list(read_records(path))
        if manifest != dict(sha256=file_hash(path), lock=digest, rows=len(records)):
            raise ValueError(f"sealed shard mismatch: {path.name}")
        for row in records:
            key = row["family"], row["regime"], row["draw"]
            if key in seen:
                raise ValueError(f"duplicate draw: {key}")
            seen.add(key)
            checkpoint = "initial" if row["regime"] == "stationary" else str(RECOVERY)
            policy = row["assessment"][checkpoint]["policy"]
            record = row["learner"]["records"].get(policy, {})
            row["checkpoint_feedback"] = "feedback" in record
            row["checkpoint_context"] = record.get("anchored", False)
            del row["learner"]
            groups[key[:2]].append(row)
    expected = {(family, regime, draw) for family, regime in groups for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    if seen != expected:
        raise ValueError(f"third panel incomplete: {len(expected - seen)} missing, {len(seen - expected)} unexpected")
    cells = []
    for key, rows in groups.items():
        result = summarize_cell(*key, rows)
        result["feedback_at_checkpoint"] = sum(row["checkpoint_feedback"] for row in rows)
        result["context_at_checkpoint"] = sum(row["checkpoint_context"] for row in rows)
        cells.append(result)
    verdict = dict(cells=len(cells), gain_pass=sum(r["gain_pass"] for r in cells),
                   gain_90_pass=sum(r["fraction_lower"] >= 0.9 for r in cells),
                   risk_pass=sum(r["risk_pass"] for r in cells),
                   mechanism_observed=sum(r["mechanism_observed"] for r in cells),
                   passed=all(r["gain_pass"] and r["risk_pass"] and r["mechanism_observed"] for r in cells))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_json(output / "verdict.json", verdict)
    print(verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "generate"):
        sub = commands.add_parser(name)
        sub.add_argument("--family", choices=FAMILIES, required=True)
        sub.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
        sub.add_argument("--output", type=Path, required=True)
    sub = commands.add_parser("summarize")
    sub.add_argument("--input", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.input, args.output)
    else:
        generate(args.family, args.shard, args.output, args.command == "smoke")
