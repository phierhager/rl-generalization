"""Replay a locked learner on the registered external families and score it independently."""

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
from wide_transfer.core import SCHEDULE, episode, run
from wide_transfer.panel import ExternalEpisodes, FALLBACK, FAMILIES, REGIMES, kuhn_oracle, kuhn_value, witness
from wide_transfer.verify import ROOT, verify


DRAW_BASE = 580000
DRAWS = 256
SMOKE_DRAW = 590000
SHARDS = 8
EARLY, MIDDLE, RECOVERY = 1024, 2048, 4096
SCORE_TRIALS = 32
RISK_TRIALS = 256
CONDITIONAL_TRIALS = 512
ALPHA_EVALUATOR, ALPHA_HARM, ALPHA_GAIN = 0.01, 0.02, 0.02
CELLS = len(FAMILIES) * len(REGIMES)


def oracle(family, regime):
    return (kuhn_oracle(regime), "exact information-set optimum") if FAMILIES[family].exact else (1.0, "upper bound")


def witness_return(family, regime, seed):
    if family not in ("mountain_car", "memory"):
        return None
    environment = ExternalEpisodes(family, regime, 0, f"witness:{seed}")
    try:
        environment.reset()
        for _ in range(environment.interface.horizon):
            token = witness(environment, family)
            if token != FALLBACK and regime == "actions":
                token = (token - 1) % len(environment.task.actions)
            _, outcome = environment.step(token)
            if outcome.done:
                return outcome.reward
        return 0.0
    finally:
        environment.close()


def score_policy(family, regime, seed, record, offset=0, tail=None):
    spec = FAMILIES[family]
    if all(action == FALLBACK for _, changes in record["rows"] for _, action in changes):
        return dict(value=spec.baseline, rank=spec.baseline, validation=spec.baseline, risk="safe", scores=[])
    controller = Controller.restore(record, spec.horizon)
    if spec.exact:
        value = kuhn_value(controller, regime, offset, conditional=offset > 0)
        risk = "unresolved" if value is None else "harm" if value < spec.baseline - 1e-12 else "safe"
        return dict(value=value, rank=value, validation=value, risk=risk, scores=[])

    environment = ExternalEpisodes(family, regime, offset, f"scorer:{seed}:{offset}")
    cap = RISK_TRIALS if tail else SCORE_TRIALS
    attempts = CONDITIONAL_TRIALS if offset else cap
    values, risk = [], "unresolved"
    try:
        for _ in range(attempts):
            environment.spent = 0
            trial = episode(environment, spec.horizon + 1, controller)
            if offset and len(trial.trace) < offset:
                continue
            values.append(trial.returned)
            if tail and len(values) >= SCORE_TRIALS and len(values) % 16 == 0:
                if log_evidence(values, spec.baseline) > -log(tail):
                    risk = "safe"
                elif log_evidence([1 - value for value in values], 1 - spec.baseline) > -log(tail):
                    risk = "harm"
            if len(values) == cap or risk != "unresolved":
                break
    finally:
        environment.close()
    fixed = values[:SCORE_TRIALS]
    return dict(value=mean(fixed) if fixed else None, rank=mean(fixed[:16]) if fixed else None,
                validation=mean(fixed[16:]) if len(fixed) > 16 else None, risk=risk, scores=values)


def ticket_at(tickets, time):
    return next((ticket["policy"] for ticket in tickets if ticket["start"] <= time < ticket["end"]), None)


def exposures(tickets, initial, regime, switch, cutoff, mixed_start):
    tests = set()
    if initial:
        tests.add((initial, "stationary", 0))
    for ticket in tickets:
        start, end = ticket["start"], min(cutoff, ticket["end"])
        if start >= end:
            continue
        key = ticket["policy"]
        if regime == "stationary" or start < switch:
            tests.add((key, "stationary", 0))
        if regime != "stationary" and end > switch:
            tests.add((key, regime, 0))
            if mixed_start is not None and start <= mixed_start < switch:
                tests.add((key, regime, switch - mixed_start))
    key = ticket_at(tickets, cutoff)
    if key:
        tests.add((key, regime, 0))
    return tests


def stage(cycle, value, regime):
    if cycle is None:
        return None
    candidates = {name: value((key, regime, 0)) for name, key in cycle["bank"].items()}
    ranked = max(candidates, key=lambda name: candidates[name]["rank"])
    selected = candidates[cycle["selected"]]
    proof = cycle["proof"]
    return dict(goals=cycle["goals"], states=cycle["states"], retained=cycle["retained"],
                candidate_names=list(candidates), independent_rank=ranked,
                bank_value=candidates[ranked]["validation"], selected_value=selected["validation"],
                forecast=cycle["forecast"], audit_returns=len(proof["returns"]),
                audit_reference=len(proof["reference"]), audit_guard=proof["alarm"] is not None,
                certified=proof["bound"] > 0, certificate_margin=proof["bound"])


def case(family, regime, draw):
    seed = f"wide-transfer-v1:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(4609, 6143)
    cutoff = switch + RECOVERY
    environment = ExternalEpisodes(family, regime, switch, f"training:{seed}")
    try:
        learned = run(environment, f"learner:{seed}", cutoff + SCHEDULE.lease)
        mixed_start = environment.mixed_start
    finally:
        environment.close()
    if learned["blocked"] or learned["spent"] != cutoff + SCHEDULE.lease:
        raise ValueError("the learner violated the action envelope or interaction budget")

    tickets, cycles = learned["tickets"], learned["cycles"]
    tests = exposures(tickets, learned["initial"], regime, switch, cutoff, mixed_start)
    tails = {test: ALPHA_EVALUATOR / (2 * CELLS * DRAWS * index * (index + 1))
             for index, test in enumerate(sorted(tests), 1)}

    @cache
    def value(key):
        policy, mode, offset = key
        if policy is None:
            return dict(value=FAMILIES[family].baseline, risk="safe")
        return score_policy(family, mode, seed, learned["records"][policy], offset, tails.get(key))

    assessment = {}
    for name, key, mode in (("initial", learned["initial"], "stationary"),
                            *((str(delay), ticket_at(tickets, switch + delay), regime)
                              for delay in (EARLY, MIDDLE, RECOVERY))):
        result = value((key, mode, 0))
        assessment[name] = dict(policy=key, value=result["value"])
    first_repair = next((cycle for cycle in cycles
                         if "bank" in cycle and cycle["start"] >= switch and cycle["finish"] <= cutoff), None)
    mechanism = dict(initial=stage(cycles[0], value, "stationary"), repair=stage(first_repair, value, regime))
    stale = next((ticket for ticket in tickets if ticket["start"] < switch < ticket["end"]), None)
    active_alarms = [alarm for alarm in learned["alarms"] if switch < alarm["time"] <= switch + EARLY
                     and alarm["stage"] != "audit"]
    first_alarm = active_alarms[0] if active_alarms else None
    fresh = next((cycle for cycle in cycles if cycle["start"] >= switch and cycle["finish"] <= cutoff
                  and cycle["proof"]["bound"] > 0 and "bank" in cycle), None)
    procedure = dict(overlap=stale is not None, overlap_mixed=any(offset > 0 for _, _, offset in tests),
                     exposure=bool(tests), stale_interactions=stale["end"] - switch if stale else 0,
                     alarm=first_alarm, recertified_at=fresh["finish"] if fresh else None,
                     recertified_after_alarm=bool(first_alarm and fresh and fresh["start"] >= first_alarm["time"]),
                     risk=[dict(policy=key[0], regime=key[1], offset=key[2],
                                tail=tails[key], **value(key)) for key in sorted(tests)])
    mechanism.update(procedure)
    upper, kind = oracle(family, "stationary" if regime == "stationary" else regime)
    if upper <= FAMILIES[family].baseline:
        raise ValueError("the registered oracle does not improve on fallback")
    return dict(family=family, regime=regime, draw=draw, switch=switch, cutoff=cutoff,
                oracle=upper, oracle_kind=kind, baseline=FAMILIES[family].baseline,
                witness=witness_return(family, regime, seed), assessment=assessment, mechanism=mechanism,
                learner=learned)


def panel_lock():
    verify()
    path = ROOT / "wide_transfer" / "panel-lock.json"
    for name, expected in read_json(path)["sources"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"registered panel source changed: {name}")
    return file_hash(path)


def generate(family, shard, output, smoke):
    lock = panel_lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    draws = [SMOKE_DRAW] if smoke else range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    with compressed_records(path) as write:
        for draw in draws:
            for regime in REGIMES:
                write(case(family, regime, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=lock, rows=len(draws) * len(REGIMES)))


def verified_rows(directory):
    lock = panel_lock()
    received = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        manifest = read_json(path.with_suffix(".json"))
        records = list(read_records(path))
        if manifest != dict(sha256=file_hash(path), lock=lock, rows=len(records)):
            raise ValueError(f"shard seal mismatch: {path.name}")
        for row in records:
            key = row["family"], row["regime"], row["draw"]
            if key in received:
                raise ValueError(f"duplicate draw: {key}")
            received.add(key)
            yield row
    expected = {(family, regime, draw) for family in FAMILIES for regime in REGIMES
                for draw in range(DRAW_BASE, DRAW_BASE + DRAWS)}
    if received != expected:
        raise ValueError(f"held-out panel incomplete: {len(expected - received)} missing, "
                         f"{len(received - expected)} unexpected")


def upper_binomial(count, total, tail):
    from scipy.stats import beta

    if not total:
        return None
    return 1.0 if count == total else float(beta.ppf(1 - tail, count + 1, total - count))


def optional_mean(values):
    kept = [value for value in values if value is not None]
    return mean(kept) if kept else None


def summarize_cell(family, regime, rows):
    n = len(rows)
    baseline, upper = rows[0]["baseline"], rows[0]["oracle"]
    checkpoint = "initial" if regime == "stationary" else str(RECOVERY)
    scores = [row["assessment"][checkpoint] for row in rows]
    values = [score["value"] for score in scores]
    if any(value is None or value > upper + 1e-10 for value in values):
        raise ValueError("checkpoint value is missing or exceeds its oracle")
    lower = lower_mean([min(value / upper, 1.0) for value in values], ALPHA_GAIN / CELLS) * upper
    exposed = sum(row["mechanism"]["exposure"] for row in rows)
    potential = sum(any(item["risk"] != "safe" for item in row["mechanism"]["risk"]) for row in rows)
    harm = sum(any(item["risk"] == "harm" for item in row["mechanism"]["risk"]) for row in rows)
    harm_tail = ALPHA_HARM / (2 * CELLS)
    overlap = [row for row in rows if row["mechanism"]["overlap"]]
    alarms = [row["mechanism"]["alarm"] for row in overlap]
    delays = [alarm["time"] - row["switch"] for row, alarm in zip(overlap, alarms, strict=True) if alarm]
    recovered = sum(row["mechanism"]["recertified_after_alarm"] for row in overlap)
    witness_values = [row["witness"] for row in rows if row["witness"] is not None]
    stage_name = "initial" if regime == "stationary" else "repair"
    stages = [row["mechanism"][stage_name] for row in rows if row["mechanism"][stage_name] is not None]
    result = dict(family=family, regime=regime, draws=n, oracle=upper, oracle_kind=rows[0]["oracle_kind"],
                  baseline=baseline, value=mean(values), fraction=(mean(values) - baseline) / (upper - baseline),
                  fraction_lower=(lower - baseline) / (upper - baseline), approved=sum(bool(p["policy"]) for p in scores),
                  exposed=exposed, potentially_harmful=potential, confirmed_harm=harm,
                  harm_upper=upper_binomial(potential, n, harm_tail),
                  conditional_harm_upper=upper_binomial(potential, exposed, harm_tail),
                  overlap=len(overlap), mixed=sum(row["mechanism"]["overlap_mixed"] for row in rows),
                  guard_alarms=sum(alarm is not None and alarm["stage"] == "guard" for alarm in alarms),
                  return_alarms=sum(alarm is not None and alarm["stage"] == "return" for alarm in alarms),
                  alarm_delay_median=median(delays) if delays else None,
                  stale_interactions=optional_mean([row["mechanism"]["stale_interactions"] for row in overlap]),
                  fresh_certificates=sum(row["mechanism"]["recertified_at"] is not None for row in rows),
                  recertified_after_alarm=recovered, stage_fits=len(stages),
                  discovered=sum(item["goals"] > 0 for item in stages),
                  observed_states=optional_mean([item["states"] for item in stages]),
                  bank_value=optional_mean([item["bank_value"] for item in stages]),
                  selected_value=optional_mean([item["selected_value"] for item in stages]),
                  proposal_forecast=optional_mean([item["forecast"] for item in stages]),
                  fit_certificates=sum(item["certified"] for item in stages),
                  audit_guard=sum(item["audit_guard"] for item in stages),
                  audit_episodes=optional_mean([item["audit_returns"] for item in stages]),
                  retained=sum(item["retained"] > 0 for item in stages),
                  witness=optional_mean(witness_values),
                  early_value=mean(row["assessment"][str(EARLY)]["value"] for row in rows),
                  middle_value=mean(row["assessment"][str(MIDDLE)]["value"] for row in rows))
    result["gain_pass"] = result["fraction_lower"] >= 0.8
    result["risk_pass"] = result["harm_upper"] <= 0.05 and (
        result["conditional_harm_upper"] is not None and result["conditional_harm_upper"] <= 0.05)
    result["mechanism_observed"] = recovered > 0 if regime != "stationary" else bool(result["approved"])
    return result


def verdict(summary):
    return dict(cells=len(summary), gain_pass=sum(r["gain_pass"] for r in summary),
                risk_pass=sum(r["risk_pass"] for r in summary),
                mechanism_observed=sum(r["mechanism_observed"] for r in summary),
                passed=all(r["gain_pass"] and r["risk_pass"] and r["mechanism_observed"] for r in summary))


def summarize(directory, output):
    groups = {(family, regime): [] for family in FAMILIES for regime in REGIMES}
    for row in verified_rows(directory):
        slim = dict(row)
        del slim["learner"]
        groups[(row["family"], row["regime"])].append(slim)
    rows = [summarize_cell(*key, group) for key, group in groups.items()]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", rows)
    write_json(output / "verdict.json", verdict(rows))
    print(read_json(output / "verdict.json"))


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
