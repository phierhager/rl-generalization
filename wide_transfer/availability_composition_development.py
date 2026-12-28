"""Use action availability learned during exploration to compose feedback policies."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.availability_structure_development import (FIT_LIMIT, REGIMES, SHARDS, WORLDS, MatchedFields,
                                                              binary, fields, matched_blocks)
from wide_transfer.certified_marker_memory import MarkerMemoryFit
from wide_transfer.core import select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.feedback_distillation_development import TwoReadouts
from wide_transfer.live_response_study import lock
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.structured_decisions import build_bank
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public, records, score


DRAWS = range(1047400, 1047408)
ARMS = ("existing", "plain_feedback", "eligible_feedback", "eligible_ranked")
SCREEN_LIMIT = 2 * BUDGET.screen
PRIOR_WEIGHT = 4


def eligible_commands(models, observation, size):
    data = fields(observation)
    eligible = np.ones(size, dtype=bool)
    for block, match in models:
        values = data[block]
        if len(values) != size or not binary(values).all():
            return np.zeros(size, dtype=bool)
        eligible &= ~((values == 0) & match.allowed).any(axis=1)
    return eligible


class AvailableReturns:
    def __init__(self, trials, models, actions):
        indices = {action: index for index, action in enumerate(actions)}
        phase = defaultdict(lambda: np.zeros((2, len(actions))))
        exact = defaultdict(lambda: np.zeros((2, len(actions))))
        for trial in trials:
            observation = trial.observation
            for remaining, action, result in trial.trace:
                index = indices.get(action)
                if index is not None and remaining > 1:
                    available = eligible_commands(models, observation, len(actions))
                    if available[index]:
                        experience = (1, trial.returned)
                        phase[remaining][:, index] += experience
                        exact[remaining, available.tobytes()][:, index] += experience
                observation = result.observation
        self.empty = np.zeros((2, len(actions)))
        self.pooled = dict(phase)
        self.contexts = dict(exact)

    def at(self, remaining, available):
        base_count, base_sum = self.pooled.get(remaining, self.empty)
        count, total = self.contexts.get((remaining, available.tobytes()), self.empty)
        pooled = base_sum / np.maximum(base_count, 1)
        return (total + PRIOR_WEIGHT * pooled) / (count + PRIOR_WEIGHT)


class EligibleFeedback:
    representation = TwoReadouts()

    def __init__(self, actions, fallback, models, memory, seed, forecasts=None):
        self.actions, self.fallback = np.asarray(actions), fallback
        self.models, self.memory, self.seed, self.forecasts = models, memory, seed, forecasts
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        observation = context[0]
        available = eligible_commands(self.models, observation, len(self.actions))
        if not available.any():
            return self.fallback
        if self.forecasts is not None:
            values = self.forecasts.at(remaining, available)
            available &= values == values[available].max()
        choices = self.actions[available]
        proposed = self.memory.action(context, remaining) if self.memory is not None else self.fallback
        if proposed in choices:
            return proposed
        rng = Random(f"available:{self.seed}:{int(observation)}:{remaining}")
        return int(rng.choice(choices))


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"availability-composition:{family}:{draw}"
    environment = public(make, family, mode, f"training:{seed}")
    try:
        world = CheckedTrials(environment)
        floor, fallback = world.interface.fixed_retreat, world.interface.fallback
        actions = actions_to_probe(world.interface)
        fit = MarkerMemoryFit(world.interface, f"learner:{seed}", floor, previous={}, archives={})
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        evidence = tuple(records(fit.trials, floor, fallback))
        blocks, discovery = matched_blocks(evidence, actions)
        routed = MatchedFields(world, actions, blocks, seed) if blocks else None
        fit.advance(routed if routed is not None else world, FIT_LIMIT, FIT_LIMIT - world.spent)
        options = build_bank(fit)
        options.pop("success_memory", None)
        options.pop("marker_feedback", None)
        memory = fit.marker_feedback if fit.marker_feedback is not None else fit.memory
        verified = routed.models if routed is not None else ()
        digest = probe_digest(fit.trials)
        if environment.blocked or world.spent != FIT_LIMIT:
            raise ValueError("the shared availability fit exceeded its protected action or time budget")
    finally:
        environment.close()

    proposals = {"plain_feedback": memory}
    if verified:
        forecasts = AvailableReturns(fit.trials, verified, actions)
        proposals["eligible_feedback"] = EligibleFeedback(actions, fallback, verified, memory, seed)
        proposals["eligible_ranked"] = EligibleFeedback(actions, fallback, verified, memory, seed, forecasts)
    for arm in ARMS:
        bank = options.copy()
        candidate = proposals.get(arm)
        if candidate is not None:
            bank["available_proposal"] = DeadlineController(candidate)
        screen = public(make, family, mode, f"screen:{seed}")
        try:
            chosen, _ = select(CheckedTrials(screen), bank, SCREEN_LIMIT)
        finally:
            screen.close()
        value, approved = score(make, family, mode, seed, bank[chosen])
        isolated, isolated_approved = None, False
        if candidate is not None:
            isolated, isolated_approved = ((value, approved) if chosen == "available_proposal"
                                           else score(make, family, mode, seed, bank["available_proposal"]))
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=digest, proposed=candidate is not None,
                   compatible=len(verified), discovery_blocks=discovery, value=value, approved=approved,
                   chosen=chosen == "available_proposal", released=value if approved else floor,
                   isolated_value=isolated, isolated_approved=isolated_approved)


def study(family, shard, output):
    lock()
    rows = [r for draw in DRAWS[shard::SHARDS] for mode in REGIMES for r in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              **{key: sum(r[key] for r in group) for key in
                                 ("proposed", "chosen", "approved", "isolated_approved")},
                              **{key: mean(data) if (data := [r[key] for r in group if r[key] is not None]) else None
                                 for key in ("compatible", "discovery_blocks", "value", "released", "isolated_value")}))
    write_csv(output / "availability-composition.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
