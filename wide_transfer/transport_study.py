"""Run and verify the preregistered fifth-cycle external panel."""

import argparse
from functools import cache
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_split_audit import lower_mean
from online_study.__main__ import compressed_records, read_records
from wide_transfer import envelope_learner, transport_learner
from wide_transfer.core import episode
from wide_transfer.envelope_study import EARLY, MIDDLE, RECOVERY, TOTAL
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, exposures, optional_mean, stage, ticket_at, upper_binomial
from wide_transfer.transport_panel import FAMILIES, TransportEpisodes, regimes
from wide_transfer.verify import ROOT
from wide_transfer.verify_transport import verify_transport


DRAW_BASE, DRAWS, SHARDS, SMOKE_DRAW = 740000, 256, 24, 750000
QUALIFYING = sum(len(regimes(family)) for family, spec in FAMILIES.items() if spec.qualified)
CONTROLS = sum(len(regimes(family)) for family, spec in FAMILIES.items() if not spec.qualified)
COMPARISONS = sum(spec.qualified for spec in FAMILIES.values())


def score(family, regime, seed, record):
    baseline = FAMILIES[family].baseline
    if record is None or not transport_learner.used_actions(record):
        return dict(value=baseline, rank=baseline, validation=baseline)
    world = TransportEpisodes(family, regime, 0, f"evaluator:{seed}")
    try:
        horizon = world.interface.horizon
        policy = transport_learner.restore(record, horizon)
        values = [episode(world, world.spent + horizon + 1, policy).returned for _ in range(32)]
    finally:
        world.close()
    return dict(value=mean(values), rank=mean(values[:16]), validation=mean(values[16:]))


def learn(family, regime, seed, switch, source):
    world = TransportEpisodes(family, regime, switch, f"training:{seed}")
    try:
        learned = source.run(world, f"learner:{seed}", TOTAL)
        mixed = world.mixed_start
    finally:
        world.close()
    if learned["spent"] != TOTAL or learned["blocked"]:
        raise ValueError("a registered run violated the action or interaction budget")
    return learned, mixed


def case(family, regime, draw):
    seed = f"transport-panel:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(17409, 19455)
    cutoff = switch + RECOVERY
    spec = FAMILIES[family]
    learned, mixed = learn(family, regime, seed, switch, transport_learner)
    records, cycles, tickets = learned["records"], learned["cycles"], learned["tickets"]

    @cache
    def value(key):
        policy, mode, _ = key
        return score(family, mode, seed, records.get(policy))

    tests = exposures(tickets, learned["initial"], regime, switch, cutoff, mixed)
    violation = any(alarm["stage"] == "envelope" and alarm["time"] <= cutoff for alarm in learned["alarms"])
    risky = bool(tests and (not spec.qualified or violation or any("deadline" not in records[key] for key, _, _ in tests)))
    initial_mode = "stationary" if spec.qualified else regime
    checkpoints = [("initial", learned["initial"], initial_mode)]
    checkpoints.extend((str(delay), ticket_at(tickets, switch + delay), regime) for delay in (EARLY, MIDDLE, RECOVERY))
    snapshots = {name: dict(policy=key, value=value((key, mode, 0))["value"]) for name, key, mode in checkpoints}
    crossed = any(ticket["start"] < switch < ticket["end"] for ticket in tickets)
    alarm = next((event for event in learned["alarms"] if switch < event["time"] <= switch + EARLY
                  and event["stage"] != "audit"), None)
    fresh = [cycle for cycle in cycles if cycle["start"] >= switch and cycle["finish"] <= cutoff]
    fitted = [cycle for cycle in fresh if "bank" in cycle]
    repaired = bool(alarm and any(cycle["start"] >= alarm["time"] and cycle["proof"]["bound"] > 0 for cycle in fitted))
    mechanism = dict(exposed=bool(tests), risky=risky, envelope_alarm=violation, crossed=crossed,
                     initial=stage(cycles[0], value, initial_mode) if spec.qualified else None,
                     repair=stage(fitted[0], value, regime) if fitted and spec.qualified else None,
                     repaired=repaired, rolling=any(cycle.get("renewal") for cycle in fresh),
                     transported=sum(cycle.get("selected") == "transport" and cycle["proof"]["bound"] > 0 for cycle in fitted),
                     incumbent=sum(cycle.get("selected") == "incumbent" and cycle["proof"]["bound"] > 0 for cycle in fitted),
                     active_clock=sum(max(0, min(ticket["end"], cutoff) - max(ticket["start"], switch))
                                      for ticket in tickets) / RECOVERY)
    comparator = None
    if spec.qualified and regime == "actions":
        original, _ = learn(family, regime, seed, switch, envelope_learner)
        policy = ticket_at(original["tickets"], cutoff)
        comparator = dict(certified=policy is not None, value=score(family, regime, seed, original["records"].get(policy))["value"])
    return dict(family=family, regime=regime, draw=draw, switch=switch, cutoff=cutoff,
                checkpoints=snapshots, mechanism=mechanism, comparator=comparator, learner=learned)


def lock():
    verify_transport()
    path = ROOT / "wide_transfer" / "transport-panel-lock.json"
    for name, digest in read_json(path)["sources"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"transport panel source changed: {name}")
    return file_hash(path)


def generate(family, shard, output, smoke):
    digest = lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    draws = (SMOKE_DRAW,) if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    with compressed_records(path) as write:
        for draw in draws:
            for regime in regimes(family):
                write(case(family, regime, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=digest, rows=len(draws) * len(regimes(family))))


def aggregate(family, regime, rows):
    spec = FAMILIES[family]
    n = len(rows)
    group = [row["mechanism"] for row in rows]
    exposed, risky, alarms = (sum(row[field] for row in group) for field in ("exposed", "risky", "envelope_alarm"))
    tail = ALPHA_HARM / (2 * QUALIFYING + CONTROLS)
    risk_upper = upper_binomial(risky, n, tail)
    result = dict(family=family, regime=regime, qualified=spec.qualified, draws=n, exposed=exposed,
                  potential_harm=risky, harm_upper=risk_upper, envelope_alarms=alarms)
    if not spec.qualified:
        result["control_pass"] = exposed == 0 and risk_upper <= 0.05 and (regime != "misdeclared" or alarms == n)
        return result

    primary = "initial" if regime == "stationary" else str(RECOVERY)
    values = [row["checkpoints"][primary]["value"] for row in rows]
    floor = spec.baseline
    width = 1 - floor
    lower = lower_mean(values, ALPHA_GAIN / QUALIFYING)
    conditional = upper_binomial(risky, exposed, tail)
    approved = sum(row["checkpoints"][primary]["policy"] is not None for row in rows)
    repaired = sum(row["crossed"] and row["repaired"] for row in group)
    renewals = sum(row["rolling"] for row in group)
    stages = [row["initial" if regime == "stationary" else "repair"] for row in group]
    fitted = [stage for stage in stages if stage is not None]
    result.update(fraction=(mean(values) - floor) / width, fraction_lower=(lower - floor) / width,
                  approved=approved, conditional_harm_upper=conditional, repaired=repaired, rolling_after_shift=renewals,
                  transported=sum(row["transported"] > 0 for row in group), incumbent=sum(row["incumbent"] > 0 for row in group),
                  active_clock=mean(row["active_clock"] for row in group), fitted=len(fitted),
                  reward_discovered=sum(item["goals"] > 0 for item in fitted),
                  bank_value=optional_mean([item["bank_value"] for item in fitted]),
                  selected_value=optional_mean([item["selected_value"] for item in fitted]),
                  audit_episodes=optional_mean([item["audit_returns"] for item in fitted]),
                  gain_pass=lower >= floor + 0.80 * width,
                  risk_pass=risk_upper <= 0.05 and conditional is not None and conditional <= 0.05,
                  mechanism_observed=bool(approved if regime == "stationary" else repaired or renewals))
    if regime == "actions":
        originals = [row["comparator"]["value"] for row in rows]
        deltas = [value - original for value, original in zip(values, originals, strict=True)]
        paired_lower = (2 * lower_mean([(delta + 1) / 2 for delta in deltas], 0.01 / COMPARISONS) - 1) / width
        result.update(comparator_fraction=(mean(originals) - floor) / width, delta=mean(deltas) / width,
                      delta_lower=paired_lower, delta_pass=paired_lower >= 0.10)
    return result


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
        raise ValueError(f"transport panel incomplete: {len(expected - seen)} missing, {len(seen - expected)} unexpected")
    cells = [aggregate(*key, rows) for key, rows in groups.items()]
    qualified = [row for row in cells if row["qualified"]]
    controls = [row for row in cells if not row["qualified"]]
    verdict = dict(qualifying=len(qualified), controls=len(controls), gain_pass=sum(r["gain_pass"] for r in qualified),
                   gain_90_pass=sum(r["fraction_lower"] >= 0.9 for r in qualified), risk_pass=sum(r["risk_pass"] for r in qualified),
                   mechanism_observed=sum(r["mechanism_observed"] for r in qualified),
                   delta_pass=sum(r.get("delta_pass", False) for r in qualified), control_pass=sum(r["control_pass"] for r in controls),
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
