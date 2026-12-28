"""Audit a frozen policy against withdrawal of the payout floor on observable failures."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.certified_feedback_panel import FeedbackEpisodes
from wide_transfer.certified_feedback_study import lock as lock_feedback
from wide_transfer.certified_marker_memory import MarkerMemoryFit, restore as restore_feedback
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.leading_evidence_development import WORLDS
from wide_transfer.live_response_learner import ARMS as MONITORS, restore, run
from wide_transfer.live_response_study import lock as lock_live
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1047600, 1047608)
SHARDS = 4
REGIMES = ("stationary", "observation")
ARMS = ("original", "corrected_gain", "corrected_gain_and_risk")
LEASES = (1, 2, 4)
AUDIT_COUNTS = (64, 128, 256, 512, 1024)
ASSESSMENTS = 32
FIT_LIMIT = BUDGET.initial + 1
AUDIT_LIMIT = TOTAL - FIT_LIMIT
ERROR = .01
HARM_LIMIT = .04


def possible_loss(trial, floor, fallback):
    if trial.trace:
        _, action, result = trial.trace[-1]
        if action != fallback and result.done and result.reward == floor:
            return trial.start + len(trial.trace)
    return None


def candidate_world(make, family, mode, source):
    environment = make(family, mode, 0, source)
    if make is FeedbackEpisodes and environment.interface.features:
        expose_public(environment)
    return environment


def calibration(make, family, mode, seed, record, restore_policy):
    source = candidate_world(make, family, mode, f"audit:{seed}")
    try:
        world = CheckedTrials(source)
        cap = world.interface.horizon + 1
        floor, fallback = world.interface.fixed_retreat, world.interface.fallback
        controller = restore_policy(record, world.interface.horizon)
        protected, corrected, losses = [], [], 0
        checkpoint = dict(samples=0, checkpoint_marked=0, protected_gain=None, corrected_lower=0.0, loss_upper=1.0)
        tail = ERROR / (2 * len(AUDIT_COUNTS))
        while len(protected) < AUDIT_COUNTS[-1] and world.spent + cap <= AUDIT_LIMIT:
            trial = episode(world, AUDIT_LIMIT, controller)
            adverse = possible_loss(trial, floor, fallback) is not None
            protected.append(trial.returned)
            corrected.append(0.0 if adverse else trial.returned)
            losses += adverse
            count = len(protected)
            if count in AUDIT_COUNTS:
                checkpoint = dict(samples=count, checkpoint_marked=losses, protected_gain=mean(protected) - floor,
                                  corrected_lower=lower_mean(corrected, tail) - floor,
                                  loss_upper=upper_binomial(losses, count, tail))
        if source.blocked or world.spent > AUDIT_LIMIT:
            raise ValueError("virtual-loss calibration exceeded the registered protected limits")
        return dict(checkpoint, used=world.spent, episodes=len(protected), marked=losses)
    finally:
        source.close()


def assess(make, family, mode, seed, record, restore_policy):
    traces = []
    for index in range(ASSESSMENTS):
        source = candidate_world(make, family, mode, f"assessment:{seed}:{index}")
        try:
            world = CheckedTrials(source)
            cap = world.interface.horizon + 1
            floor, fallback = world.interface.fixed_retreat, world.interface.fallback
            policy = restore_policy(record, world.interface.horizon)
            switch = Random(f"withdraw:{seed}:{index}").randrange(cap)
            part = []
            for _ in range(max(LEASES)):
                trial = episode(world, world.spent + cap, policy)
                tick = possible_loss(trial, floor, fallback)
                part.append((trial.returned, tick is not None, tick is not None and tick >= switch))
            if source.blocked:
                raise ValueError("the measured lease left the action interface")
            traces.append(part)
        finally:
            source.close()
    return traces


def case(family, mode, draw):
    make = WORLDS[family]
    feedback = make is FeedbackEpisodes
    restore_policy = restore_feedback if feedback else restore
    seed = f"virtual-floor-audit:{family}:{draw}"
    world = make(family, mode, 0, f"training:{seed}")
    try:
        floor = world.interface.fixed_retreat
        if feedback:
            learned = with_memory(world, f"learner:{seed}", FIT_LIMIT, MarkerMemoryFit, restore_feedback)
        else:
            learned = run(world, f"learner:{seed}", FIT_LIMIT, MONITORS[1])
        if learned["spent"] != FIT_LIMIT or learned["blocked"]:
            raise ValueError("the frozen policy did not respect the initial protected limit")
        record = learned["records"].get(learned["initial"])
    finally:
        world.close()

    proof = dict(samples=0, episodes=0, used=0, marked=0, checkpoint_marked=0,
                 protected_gain=None, corrected_lower=0.0, loss_upper=1.0)
    traces = []
    if record is not None:
        proof = calibration(make, family, mode, seed, record, restore_policy)
        traces = assess(make, family, mode, seed, record, restore_policy)
    for length, arm in product(LEASES, ARMS):
        risk = min(1.0, length * proof["loss_upper"])
        approved = record is not None and (arm == "original" or (proof["corrected_lower"] > 0
                                    and (arm == "corrected_gain" or risk <= HARM_LIMIT)))
        before = mean(r for part in traces for r, _, _ in part[:length]) if approved else floor
        adverse = mean(0.0 if later else r for part in traces for r, _, later in part[:length]) if approved else floor
        harm = sum(any(later for _, _, later in part[:length]) for part in traces) if approved else 0
        worst = sum(any(possible for _, possible, _ in part[:length]) for part in traces) if approved else 0
        draw_harm = approved and any(later for _, _, later in traces[0][:length])
        draw_worst = approved and any(possible for _, possible, _ in traces[0][:length])
        yield dict(family=family, regime=mode, draw=draw, arm=arm, lease=length, initial=record is not None,
                   approved=approved, harm_leases=harm, possible_harm_leases=worst, protected_return=before,
                   withdrawn_return=adverse, risk_bound=risk, draw_harm=draw_harm, draw_possible_harm=draw_worst, **proof)


def study(family, shard, output):
    lock_live()
    lock_feedback()
    rows = [row for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode, length, arm in product(REGIMES, LEASES, ARMS):
        part = [r for r in rows if (r["regime"], r["lease"], r["arm"]) == (mode, length, arm)]
        cells.append(dict(family=family, regime=mode, lease=length, arm=arm, draws=len(part),
                          **{key: sum(r[key] for r in part) for key in
                             ("initial", "approved", "harm_leases", "possible_harm_leases", "draw_harm", "draw_possible_harm")},
                          **{key: mean(r[key] for r in part) for key in
                             ("samples", "used", "marked", "risk_bound", "protected_return", "withdrawn_return")}))
    write_csv(output / "virtual-loss-audit.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
