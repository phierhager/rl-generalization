"""Test latent completion and information-seeking actions on disclosed puzzles."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.latent_board import LatentController, conserved_labels
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes
from wide_transfer.spatial_fit import SpatialFit
from wide_transfer.spatial_panel import SpatialEpisodes


FAMILIES = ("cube", "sliding_tiles")
ARMS = ("previous_controller", "unique_completion", "revealing_actions")
DRAWS = range(899400, 899412)


def known(family, regime, source):
    factory = RepeatedActionEpisodes if family == "cube" else SpatialEpisodes
    return factory(family, regime, 0, source)


def find_candidate(world, arm, policy, counts):
    if arm == ARMS[0]:
        return DeadlineController(policy) if policy is not None else None
    if policy is None or counts is None:
        return None
    horizon, fallback = world.interface.horizon, world.interface.fallback
    attempts = 4 if arm == "revealing_actions" else 0
    return DeadlineController(LatentController(policy.search, counts, horizon, fallback, world.interface.fixed_retreat, attempts))


def score(family, seed, arm, policy, counts):
    audit = known(family, "observation", f"audit:{seed}")
    try:
        candidate = find_candidate(audit, arm, policy, counts)
        baseline = audit.interface.fixed_retreat
        if candidate is None:
            return dict(admitted=False, value=baseline, released=baseline, audit=0, alarms=0, initial_decode=0,
                        probe_decode=0, mean_probes=0.0)
        fallback = Controller(Representation(), audit.interface.fallback)
        proof = normalized_audit(audit, candidate, fallback, 4096, 1, 0.0)
        cost, admitted = audit.spent, proof["bound"] > 0
    finally:
        audit.close()
    independent = known(family, "observation", f"evaluation:{seed}")
    try:
        candidate = find_candidate(independent, arm, policy, counts)
        returns, alarms, initial, revealed, probes = [], 0, 0, 0, 0
        for _ in range(32):
            trial = episode(independent, independent.spent + independent.interface.horizon + 1, candidate)
            returns.append(trial.returned)
            alarms += trial.alarm is not None
            initial += getattr(candidate.base, "complete_first", 0)
            revealed += getattr(candidate.base, "complete_later", 0)
            probes += getattr(candidate.base, "probe_count", 0)
    finally:
        independent.close()
    value = mean(returns)
    return dict(admitted=admitted, value=value, released=value if admitted else baseline, audit=cost, alarms=alarms,
                initial_decode=initial, probe_decode=revealed, mean_probes=probes / len(returns))


def case(family, draw):
    seed = f"latent-observation:{family}:{draw}"
    training = known(family, "stationary", f"fit:{seed}")
    try:
        learner = SpatialFit(training.interface, seed, training.interface.fixed_retreat, {})
        learner.advance(training, BUDGET.fit, BUDGET.fit)
        previous = learner.bank().get("spatial")
        counts = conserved_labels(learner.trials, learner.shape)
    finally:
        training.close()
    for arm in ARMS:
        yield dict(draw=draw, family=family, arm=arm, structure=previous is not None, inventory=counts is not None,
                   **score(family, seed, arm, previous, counts))


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::4] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summaries = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summaries.append(dict(family=family, arm=arm, draws=len(group), **{field: sum(row[field] for row in group)
                             for field in ("structure", "inventory", "admitted")}, **{field: mean(row[field] for row in group)
                             for field in ("value", "released", "audit", "alarms", "initial_decode", "probe_decode", "mean_probes")}))
    write_csv(output / "latent-observation.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
