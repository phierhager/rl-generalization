"""Measure how a known outcome floor changes the cost of certifying gain."""

import argparse
from math import log
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import logsumexp

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import BET_FRACTIONS, lower_mean
from online_study.__main__ import read_records
from online_study.learning import ALPHA, Controller, Representation
from wide_transfer import envelope_study
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, restore
from wide_transfer.envelope_panel import FAMILIES, EnvelopeEpisodes, regimes
from wide_transfer.evidence_budget import audit
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, empty_proof


FAMILY_NAMES = ("ball_in_cup", "doorkey")
PROBE_BUDGET = 4096
SHARDS = 4
ARMS = ("split", "normalized", "normalized_margin")
REFERENCE_CHECKS = 4


def normalized_audit(environment, candidate, reference, limit, attempt, gain_floor):
    interface = environment.interface
    if not interface.can_preserve_retreat or not isinstance(candidate, DeadlineController):
        return empty_proof("unverified_envelope")
    cap = interface.horizon + 1
    floor = interface.fixed_retreat
    width = 1 - floor
    if width <= 0 or gain_floor >= width:
        return empty_proof("unattainable_gain")
    checked = CheckedTrials(environment)
    tail = ALPHA / (2 * attempt * (attempt + 1))
    reference_values, values, excess, missing = [], [], [], []
    wealth = np.zeros_like(BET_FRACTIONS)
    bound, alarm, reason = 0.0, None, "budget"
    try:
        for _ in range(REFERENCE_CHECKS):
            if environment.spent + 2 + cap > limit:
                break
            reference_values.append(episode(checked, limit, reference).returned)
        while len(reference_values) == REFERENCE_CHECKS and environment.spent + cap <= limit:
            trial = episode(checked, limit, candidate)
            values.append(trial.returned)
            missing.append(float(candidate.representation.start(trial.observation) not in candidate.table))
            if trial.alarm:
                alarm, reason = trial.alarm, "guard"
                break
            excess.append((trial.returned - floor) / width)
            if gain_floor > 0:
                wealth += np.log(1 - BET_FRACTIONS + BET_FRACTIONS * excess[-1] * width / gain_floor)
                enough = logsumexp(wealth) - log(len(wealth)) > -log(tail)
            else:
                enough = excess[-1] > 0
            if enough:
                bound = width * lower_mean(excess, tail)
                if bound > gain_floor:
                    reason = "gain"
                    break
    except EnvelopeBreach:
        bound, alarm, reason = 0.0, (environment.spent, False), "unverified_envelope"
    return dict(bound=bound, upper=floor, returns=values, reference=reference_values, missing=missing,
                alarm=alarm, reason=reason)


def records(family, directory, shard):
    digest = envelope_study.lock()
    eligible = range(envelope_study.DRAW_BASE + shard, envelope_study.DRAW_BASE + 32, SHARDS)
    all_draws, seen = set(), set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"unverified fourth-cycle shard: {path.name}")
        for row in rows:
            key = row["family"], row["regime"], row["draw"]
            if key in all_draws or row["learner"]["spent"] != envelope_study.TOTAL or row["learner"]["blocked"]:
                raise ValueError(f"invalid fourth-cycle draw: {key}")
            all_draws.add(key)
            if row["regime"] == "stationary" and row["draw"] in eligible:
                learned = row["learner"]
                seen.add(row["draw"])
                yield row["draw"], learned["records"][learned["cycles"][0]["policy"]]
    expected = {(family, regime, draw) for regime in regimes(family)
                for draw in range(envelope_study.DRAW_BASE, envelope_study.DRAW_BASE + envelope_study.DRAWS)}
    if all_draws != expected or seen != set(eligible):
        raise ValueError("fourth-cycle source family is incomplete")


def compare(family, regime, draw, record, arm, value):
    seed = f"normalized-audit:{family}:{draw}"
    world = EnvelopeEpisodes(family, regime, 0, f"checking:{seed}")
    try:
        candidate = restore(record, world.interface.horizon)
        reference = Controller(Representation(), world.interface.fallback)
        if not isinstance(candidate, DeadlineController):
            proof = empty_proof("no_guarded_proposal")
        elif arm == "split":
            proof = audit(world, candidate, reference, PROBE_BUDGET, 64, 1)
        else:
            margin = 0.10 * (1 - world.baseline) if arm == "normalized_margin" else 0.0
            proof = normalized_audit(world, candidate, reference, PROBE_BUDGET, 1, margin)
        interactions = world.spent
    finally:
        world.close()
    approved = proof["reason"] == "gain" and proof["bound"] > 0
    baseline = FAMILIES[family].baseline
    return dict(family=family, regime=regime, draw=draw, arm=arm, approved=approved, bound=proof["bound"],
                interactions=interactions, value=value, harmful=approved and value < baseline,
                gain=(value - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, directory, output):
    rows = []
    for draw, record in records(family, directory, shard):
        for regime in regimes(family):
            value = envelope_study.score(family, regime, f"test:normalized-audit:{family}:{draw}", record)["value"]
            rows.extend(compare(family, regime, draw, record, arm, value) for arm in ARMS)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for regime in regimes(family):
        for arm in ARMS:
            group = [row for row in rows if row["regime"] == regime and row["arm"] == arm]
            summary.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                                approved=sum(row["approved"] for row in group), harmful=sum(row["harmful"] for row in group),
                                interactions=mean(row["interactions"] for row in group), gain=mean(row["gain"] for row in group)))
    write_csv(output / "audit.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILY_NAMES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.input, args.output)
