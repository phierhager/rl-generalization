"""Verify, score, and report the second fully held-out external panel."""

import argparse
from functools import cache
from math import log
from pathlib import Path
from random import Random
from statistics import mean, median

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_split_audit import log_evidence, lower_mean
from online_study.__main__ import compressed_records, read_records
from online_study.learning import Controller
from wide_transfer import core
from wide_transfer.evidence_budget import BUDGET, run
from wide_transfer.evidence_panel import FAMILIES, REGIMES, EvidenceEpisodes, board_value, memory_value, oracle
from wide_transfer.panel import FALLBACK
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, ALPHA_EVALUATOR, exposures, optional_mean, stage
from wide_transfer.study import ticket_at, upper_binomial
from wide_transfer.verify import ROOT
from wide_transfer.verify_evidence_budget import verify_evidence_budget


DRAW_BASE = 620000
DRAWS = 256
SMOKE_DRAW = 630000
SHARDS = 12
SHORT, MEDIUM, RECOVERY = 1024, 4096, 8192
CELLS = len(FAMILIES) * len(REGIMES)


def evaluate(family, regime, seed, record, offset=0, tail=None):
    spec = FAMILIES[family]
    if all(action == FALLBACK for _, changes in record["rows"] for _, action in changes):
        return dict(value=spec.baseline, rank=spec.baseline, validation=spec.baseline, risk="safe", scores=[])
    controller = Controller.restore(record, spec.horizon)
    if spec.exact:
        measure = board_value if family == "tictactoe" else memory_value
        value = measure(controller, regime, offset)
        risk = "unresolved" if value is None else "harm" if value < spec.baseline - 1e-12 else "safe"
        return dict(value=value, rank=value, validation=value, risk=risk, scores=[])

    environment = EvidenceEpisodes(family, regime, offset, f"evaluation:{seed}:{offset}")
    maximum = 256 if tail else 32
    visits, risk = [], "unresolved"
    try:
        for _ in range(512 if offset else maximum):
            environment.spent = 0
            trial = core.episode(environment, spec.horizon + 1, controller)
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


def fixed_allocator(family, seed):
    environment = EvidenceEpisodes(family, "stationary", 0, f"training:{seed}")
    schedule = core.Schedule(initial=BUDGET.initial, fit=BUDGET.fit, screen=BUDGET.screen,
                             repair_fit=BUDGET.repair_fit, repair_total=BUDGET.repair_total,
                             renew=BUDGET.renew, lease=BUDGET.lease)
    try:
        result = core.run(environment, f"learner:{seed}", BUDGET.initial + environment.interface.horizon + 1, schedule)
    finally:
        environment.close()
    policy = result["initial"]
    value = FAMILIES[family].baseline if policy is None else evaluate(
        family, "stationary", seed, result["records"][policy])["value"]
    return dict(value=value, certified=policy is not None, proof=result["cycles"][0]["proof"])


def case(family, regime, draw):
    seed = f"wide-transfer-evidence:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(17409, 19455)
    cutoff = switch + RECOVERY
    env = EvidenceEpisodes(family, regime, switch, f"training:{seed}")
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
        return evaluate(family, mode, seed, learner["records"][policy], offset, tails.get(key))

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
                fixed=fixed_allocator(family, seed) if regime == "stationary" else None)


def lock():
    verify_evidence_budget()
    manifest = ROOT / "wide_transfer" / "evidence-panel-lock.json"
    for path, digest in read_json(manifest)["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"second-cycle panel source changed: {path}")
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


def summarize_cell(family, regime, rows):
    n = len(rows)
    baseline, upper = rows[0]["baseline"], rows[0]["oracle"]
    checkpoint = "initial" if regime == "stationary" else str(RECOVERY)
    scores = [row["assessment"][checkpoint] for row in rows]
    values = [score["value"] for score in scores]
    if upper <= baseline or any(value is None or value > upper + 1e-10 for value in values):
        raise ValueError("invalid registered oracle comparison")
    lower = lower_mean([min(value / upper, 1.0) for value in values], ALPHA_GAIN / CELLS) * upper
    exposed = sum(row["mechanism"]["exposure"] for row in rows)
    potential = sum(any(check["risk"] != "safe" for check in row["mechanism"]["risks"]) for row in rows)
    harm = sum(any(check["risk"] == "harm" for check in row["mechanism"]["risks"]) for row in rows)
    harm_tail = ALPHA_HARM / (2 * CELLS)
    harm_upper, conditional = upper_binomial(potential, n, harm_tail), upper_binomial(potential, exposed, harm_tail)
    overlap = [row for row in rows if row["mechanism"]["overlap"]]
    alarms = [row["mechanism"]["alarm"] for row in overlap]
    delays = [alarm["time"] - row["switch"] for row, alarm in zip(overlap, alarms, strict=True) if alarm]
    approved = sum(score["policy"] is not None for score in scores)
    recertified = sum(row["mechanism"]["recertified"] for row in overlap)
    stage_name = "initial" if regime == "stationary" else "repair"
    stages = [row["mechanism"][stage_name] for row in rows if row["mechanism"][stage_name] is not None]
    fixed = [row["fixed"] for row in rows if row["fixed"] is not None]
    return dict(family=family, regime=regime, n=n, oracle=upper, oracle_kind=rows[0]["oracle_kind"],
                baseline=baseline, value=mean(values), fraction=(mean(values) - baseline) / (upper - baseline),
                fraction_lower=(lower - baseline) / (upper - baseline), approved=approved, exposed=exposed,
                potentially_harmful=potential, confirmed_harm=harm, harm_upper=harm_upper,
                conditional_harm_upper=conditional, overlap=len(overlap),
                mixed=sum(row["mechanism"]["mixed"] for row in rows),
                guard_alarms=sum(alarm is not None and alarm["stage"] == "guard" for alarm in alarms),
                support_alarms=sum(alarm is not None and alarm["stage"] == "support" for alarm in alarms),
                return_alarms=sum(alarm is not None and alarm["stage"] == "return" for alarm in alarms),
                alarm_delay_median=median(delays) if delays else None,
                stale_interactions=optional_mean([row["mechanism"]["stale_interactions"] for row in overlap]),
                fresh_certificates=sum(bool(row["mechanism"]["fresh"]) for row in rows),
                recertified_after_alarm=recertified, stage_fits=len(stages),
                discovery=sum(item["goals"] > 0 for item in stages),
                observed_states=optional_mean([item["states"] for item in stages]),
                retained=sum(item["retained"] > 0 for item in stages),
                bank_value=optional_mean([item["bank_value"] for item in stages]),
                selected_value=optional_mean([item["selected_value"] for item in stages]),
                audit_guard=sum(item["audit_guard"] for item in stages),
                audit_episodes=optional_mean([item["audit_returns"] for item in stages]),
                fit_interactions=mean(row["mechanism"]["fit_interactions"] for row in rows),
                no_proposal=mean(row["mechanism"]["no_proposal"] for row in rows),
                futile=mean(row["mechanism"]["futile"] for row in rows),
                early_value=mean(row["assessment"][str(SHORT)]["value"] for row in rows),
                middle_value=mean(row["assessment"][str(MEDIUM)]["value"] for row in rows),
                fixed_value=optional_mean([row["value"] for row in fixed]),
                fixed_certificates=sum(row["certified"] for row in fixed) if fixed else None,
                gain_pass=lower >= baseline + 0.8 * (upper - baseline),
                risk_pass=harm_upper <= 0.05 and conditional is not None and conditional <= 0.05,
                mechanism_observed=bool(approved if regime == "stationary" else recertified))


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
            del row["learner"]
            groups[key[:2]].append(row)
    expected = {(family, regime, draw) for family, regime in groups for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    if seen != expected:
        raise ValueError(f"second panel incomplete: {len(expected - seen)} missing, {len(seen - expected)} unexpected")
    cells = [summarize_cell(*key, rows) for key, rows in groups.items()]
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
