"""Verify held-out performance under the outcome envelope and its controls."""

import argparse
from functools import cache
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_split_audit import lower_mean
from online_study.__main__ import compressed_records, read_records
from wide_transfer.core import episode
from wide_transfer.envelope_learner import BUDGET, restore, run
from wide_transfer.envelope_panel import FAMILIES, EnvelopeEpisodes, regimes
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, exposures, optional_mean, stage, ticket_at, upper_binomial
from wide_transfer.typed_study import only_retreat
from wide_transfer.verify import ROOT
from wide_transfer.verify_envelope import verify_envelope


DRAW_BASE = 680000
DRAWS = 256
SMOKE_DRAW = 690000
SHARDS = 24
EARLY, MIDDLE, RECOVERY, TOTAL = 1024, 4096, 8192, 28672
QUALIFIED = sum(len(regimes(family)) for family, spec in FAMILIES.items() if spec.qualified)
CONTROLS = sum(len(regimes(family)) for family, spec in FAMILIES.items() if not spec.qualified)


def score(family, regime, seed, record):
    baseline = FAMILIES[family].baseline
    raw = record.get("deadline", record)
    if only_retreat(raw):
        return dict(value=baseline, rank=baseline, validation=baseline)
    world = EnvelopeEpisodes(family, regime, 0, f"envelope-evaluator:{seed}")
    try:
        horizon = world.interface.horizon
        policy = restore(record, horizon)
        values = [episode(world, world.spent + horizon + 1, policy).returned for _ in range(32)]
    finally:
        world.close()
    return dict(value=mean(values), rank=mean(values[:16]), validation=mean(values[16:]))


def case(family, regime, draw):
    seed = f"wide-transfer-envelope:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(17409, 19455)
    cutoff = switch + RECOVERY
    world = EnvelopeEpisodes(family, regime, switch, f"training:{seed}")
    try:
        learned = run(world, f"learner:{seed}", TOTAL)
        mixed = world.mixed_start
    finally:
        world.close()
    if learned["spent"] != TOTAL or learned["blocked"]:
        raise ValueError("the learner violated its action envelope or fixed interaction budget")

    spec = FAMILIES[family]
    tests = exposures(learned["tickets"], learned["initial"], regime, switch, cutoff, mixed)
    envelope_alarm = any(a["stage"] == "envelope" and a["time"] <= cutoff for a in learned["alarms"])
    risky = bool(tests and (not spec.qualified or envelope_alarm
                           or any("deadline" not in learned["records"][key] for key, _, _ in tests)))

    @cache
    def value(key):
        policy, mode, _ = key
        if policy is None:
            return dict(value=spec.baseline)
        return score(family, mode, seed, learned["records"][policy])

    initial = learned["initial"]
    snapshots = [("initial", initial, "stationary" if spec.qualified else regime)]
    snapshots.extend((str(delay), ticket_at(learned["tickets"], switch + delay), regime)
                     for delay in (EARLY, MIDDLE, RECOVERY))
    assessment = {name: dict(policy=key, value=value((key, mode, 0))["value"]) for name, key, mode in snapshots}
    cycles, tickets = learned["cycles"], learned["tickets"]
    crossed = any(ticket["start"] < switch < ticket["end"] for ticket in tickets)
    first_alarm = next((alarm for alarm in learned["alarms"] if switch < alarm["time"] <= switch + EARLY
                        and alarm["stage"] != "audit"), None)
    fresh_fits = [cycle for cycle in cycles if "bank" in cycle and cycle["start"] >= switch and cycle["finish"] <= cutoff]
    repaired = bool(first_alarm and any(cycle["start"] >= first_alarm["time"] and cycle["proof"]["bound"] > 0
                                       for cycle in fresh_fits))
    established = any(cycle.get("renewal") and cycle["start"] >= switch and cycle["finish"] <= cutoff
                      for cycle in cycles)
    initial_stage = stage(cycles[0], value, snapshots[0][2]) if spec.qualified else None
    repair_stage = stage(fresh_fits[0], value, regime) if fresh_fits and spec.qualified else None
    mechanism = dict(exposed=bool(tests), risky=risky, observed_envelope_alarm=envelope_alarm, crossed=crossed,
                     alarm=first_alarm, repaired=repaired, rolling_after_shift=established,
                     initial=initial_stage, repair=repair_stage,
                     initial_proof=cycles[0]["finish"] if initial else None,
                     active_fraction=sum(max(0, min(ticket["end"], cutoff) - max(ticket["start"], switch))
                                         for ticket in tickets) / RECOVERY)
    return dict(family=family, regime=regime, draw=draw, switch=switch, cutoff=cutoff, baseline=spec.baseline,
                qualified=spec.qualified, assessment=assessment, mechanism=mechanism, learner=learned)


def lock():
    verify_envelope()
    path = ROOT / "wide_transfer" / "envelope-panel-lock.json"
    for name, digest in read_json(path)["sources"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"outcome envelope panel source changed: {name}")
    return file_hash(path)


def generate(family, shard, output, smoke):
    digest = lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    draws = [SMOKE_DRAW] if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    with compressed_records(path) as write:
        for draw in draws:
            for mode in regimes(family):
                write(case(family, mode, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=digest, rows=len(draws) * len(regimes(family))))


def aggregate(family, regime, rows):
    spec = FAMILIES[family]
    n = len(rows)
    group = [row["mechanism"] for row in rows]
    exposed = sum(row["exposed"] for row in group)
    risky = sum(row["risky"] for row in group)
    alarms = sum(row["observed_envelope_alarm"] for row in group)
    tail = ALPHA_HARM / (2 * QUALIFIED + CONTROLS)
    unconditional = upper_binomial(risky, n, tail)
    if not spec.qualified:
        passed = exposed == 0 and unconditional <= 0.05 and (regime != "misdeclared" or alarms == n)
        return dict(family=family, regime=regime, qualified=False, draws=n, exposed=exposed,
                    potential_harm=risky, harm_upper=unconditional, envelope_alarms=alarms, control_pass=passed)

    primary = "initial" if regime == "stationary" else str(RECOVERY)
    values = [row["assessment"][primary]["value"] for row in rows]
    baseline = spec.baseline
    lower = lower_mean(values, ALPHA_GAIN / QUALIFIED)
    conditional = upper_binomial(risky, exposed, tail)
    approved = sum(row["assessment"][primary]["policy"] is not None for row in rows)
    repaired = sum(row["crossed"] and row["repaired"] for row in group)
    fresh_renewals = sum(row["rolling_after_shift"] for row in group)
    stages = [row["initial" if regime == "stationary" else "repair"] for row in group]
    fitted = [stage for stage in stages if stage is not None]
    return dict(family=family, regime=regime, qualified=True, draws=n, oracle=1.0, baseline=baseline,
                fraction=(mean(values) - baseline) / (1 - baseline),
                fraction_lower=(lower - baseline) / (1 - baseline), approved=approved, exposed=exposed,
                potential_harm=risky, harm_upper=unconditional, conditional_harm_upper=conditional,
                envelope_alarms=alarms, crossed=sum(row["crossed"] for row in group), repaired=repaired,
                rolling_after_shift=fresh_renewals, active_clock=mean(row["active_fraction"] for row in group),
                fitted=len(fitted), reward_discovered=sum(item["goals"] > 0 for item in fitted),
                bank_value=optional_mean([item["bank_value"] for item in fitted]),
                selected_value=optional_mean([item["selected_value"] for item in fitted]),
                audit_episodes=optional_mean([item["audit_returns"] for item in fitted]),
                early_value=mean(row["assessment"][str(EARLY)]["value"] for row in rows),
                middle_value=mean(row["assessment"][str(MIDDLE)]["value"] for row in rows),
                gain_pass=lower >= baseline + 0.8 * (1 - baseline),
                risk_pass=unconditional <= 0.05 and conditional is not None and conditional <= 0.05,
                mechanism_observed=bool(approved if regime == "stationary" else repaired or fresh_renewals))


def summarize(directory, output):
    digest = lock()
    groups = {(family, regime): [] for family in FAMILIES for regime in regimes(family)}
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
        raise ValueError(f"outcome envelope panel incomplete: {len(expected - seen)} missing, "
                         f"{len(seen - expected)} unexpected")
    cells = [aggregate(*key, rows) for key, rows in groups.items()]
    qualified = [row for row in cells if row["qualified"]]
    controls = [row for row in cells if not row["qualified"]]
    verdict = dict(qualified=len(qualified), controls=len(controls), gain_pass=sum(r["gain_pass"] for r in qualified),
                   gain_90_pass=sum(r["fraction_lower"] >= 0.9 for r in qualified),
                   risk_pass=sum(r["risk_pass"] for r in qualified),
                   mechanism_observed=sum(r["mechanism_observed"] for r in qualified),
                   control_pass=sum(r["control_pass"] for r in controls),
                   passed=all(r["gain_pass"] and r["risk_pass"] and r["mechanism_observed"] for r in qualified)
                   and all(r["control_pass"] for r in controls))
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
