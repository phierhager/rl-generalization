"""Separate deadline safety and renewal availability in fixed-policy development."""

import argparse
from math import log
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_split_audit import log_evidence, lower_mean
from online_study.learning import ALPHA, Controller, Representation
from wide_transfer import typed_study
from wide_transfer.core import episode
from wide_transfer.deployment_timing import verified_cases
from wide_transfer.evidence_budget import BUDGET, audit
from wide_transfer.typed_learner import deploy
from wide_transfer.typed_panel import REGIMES, TypedEpisodes
from wide_transfer.typed_portfolio import restore
from wide_transfer.typed_reuse import ORIGINAL_LOCK


START_DRAWS = range(typed_study.DRAW_BASE, typed_study.DRAW_BASE + 24)
METHODS = ("separate", "rolling")
DEADLINE = (False, True)
REFERENCE = 0.25
TOTAL = 12288
RECOVERY = 4096


class Deadline:
    """Reserve the last known decision for retreat in a shielded candidate."""

    def __init__(self, base):
        self.base = base
        self.representation = base.representation
        self.fallback = base.fallback
        self.guards = base.guards
        self.table = base.table

    def action(self, context, remaining, abort=False):
        return self.fallback if remaining == 1 else self.base.action(context, remaining, abort)


def fixed_candidates(directory):
    candidates = {}
    rows = verified_cases(typed_study, directory, ("pendulum",), ORIGINAL_LOCK)
    for row in rows:
        if row["regime"] == "stationary" and row["draw"] in START_DRAWS:
            learned = row["learner"]
            if learned["initial"]:
                record = learned["records"][learned["initial"]]
                candidates[row["draw"]] = restore(record, 200)
    return candidates


def rolling_proof(returns, proof, attempt):
    if not returns:
        return None
    tail = ALPHA / (2 * attempt * (attempt + 1))
    upper = proof["upper"]
    if log_evidence(returns, upper) <= -log(tail):
        return None
    margin = lower_mean(returns, tail, upper) - upper
    return dict(proof, bound=margin, returns=returns) if margin > 0 else None


def run(candidate, seed, regime, switch, method):
    environment = TypedEpisodes("pendulum", regime, switch, f"lease:{seed}")
    baseline = Controller(Representation(), environment.interface.fallback)
    proof = None
    tickets = []
    events = []
    attempt = 0
    horizon = environment.interface.horizon
    try:
        while environment.spent + horizon + 3 <= TOTAL:
            if proof is None:
                attempt += 1
                limit = min(TOTAL, environment.spent + BUDGET.renew)
                proof = audit(environment, candidate, baseline, limit, BUDGET.reference_trials, attempt)
                if proof["bound"] <= 0:
                    proof = None
                    continue
            start = environment.spent
            returns, alarm = deploy(environment, candidate, TOTAL, BUDGET, proof)
            tickets.append((start, environment.spent, returns))
            if alarm:
                events.append(alarm["time"])
            if environment.spent == start:
                break
            proof = rolling_proof(returns, proof, attempt + 1) if method == "rolling" and not alarm else None
            if proof is not None:
                attempt += 1
    finally:
        environment.close()
    return tickets, events


def independent_value(candidate, regime, seed):
    environment = TypedEpisodes("pendulum", regime, 0, f"lease-value:{seed}")
    try:
        values = [episode(environment, environment.spent + environment.interface.horizon + 1, candidate).returned
                  for _ in range(32)]
        return mean(values)
    finally:
        environment.close()


def report(directory, output, regime):
    rows = []
    for draw, base in fixed_candidates(directory).items():
        seed = f"deadline-development:{draw}"
        switch = Random(f"change:{seed}").randint(4609, 6143)
        checkpoint = switch + RECOVERY
        for shield in DEADLINE:
            candidate = Deadline(base) if shield else base
            value = independent_value(candidate, regime, seed)
            if shield and value < REFERENCE:
                raise ValueError("the deadline shield failed its Pendulum safety condition")
            for method in METHODS:
                tickets, alarms = run(candidate, seed, regime, switch, method)
                live = any(start <= checkpoint < finish for start, finish, _ in tickets)
                elapsed = sum(max(0, min(finish, checkpoint) - max(start, switch)) for start, finish, _ in tickets)
                exposed = any(start < checkpoint and finish > switch for start, finish, _ in tickets)
                rows.append(dict(draw=draw, shield=shield, regime=regime, method=method, active=live,
                                 active_fraction=elapsed / RECOVERY, exposed=exposed,
                                 observed_value=value, effective_gain=(value - REFERENCE) / 0.75 if live else 0,
                                 estimated_harm=exposed and value < REFERENCE,
                                 alarms=sum(switch <= time <= checkpoint for time in alarms)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for shield in DEADLINE:
        for method in METHODS:
            group = [row for row in rows if (row["shield"], row["method"]) == (shield, method)]
            summary.append(dict(shield=shield, method=method, regime=regime, draws=len(group),
                                active_fraction=mean(row["active_fraction"] for row in group),
                                checkpoint_gain=mean(row["effective_gain"] for row in group),
                                active=sum(row["active"] for row in group),
                                estimated_harm=sum(row["estimated_harm"] for row in group)))
    write_csv(output / "leases.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.input, args.output, args.regime)
