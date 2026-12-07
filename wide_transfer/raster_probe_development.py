"""Compare observation-directed repair probes with uniform protected probes."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.conjunctive_exploration_development import early_exit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.learned_readout_memory_development import native, raw
from wide_transfer.raster_effects import UNIT, choose_raster
from wide_transfer.raster_effects_development import score_policy
from wide_transfer.raster_repair_development import FAMILY, collect
from wide_transfer.raster_transport import GuardedCoverage, transport
from wide_transfer.spatial_permutation import perfect_matching
from wide_transfer.temporal_portfolio_panel import lock
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("uniform", "observable_disagreement")
REGIMES = ("stationary", "actions", "observation", "dynamics")
DRAWS = range(1060900, 1060908)
SHARDS = 4
SMOKE = 1060960
BUDGETS = (512, 1024, 2048)
RANDOM_CHANCE = .20


class DirectedProbes:
    def __init__(self, layout, actions, seed, directed):
        self.layout, self.actions = layout, actions
        self.rng, self.directed = Random(seed), directed
        observed = tuple(dict(layout.commands).values()) if layout is not None else ()
        if observed and len(observed) < len(actions):
            observed = tuple(product(*(tuple(sorted(set(values))) for values in zip(*observed, strict=True))))
        self.motions = np.asarray(observed)
        self.edges = np.ones((len(actions), len(actions)), dtype=bool)
        self.enabled = directed and len(set(observed)) == len(actions)
        self.queries = 0

    def action(self, readout, fold):
        if not self.enabled or fold != 0 or self.rng.random() < RANDOM_CHANCE:
            return self.rng.choice(self.actions)
        previous = self.layout.positions(readout).reshape(-1, 2)
        available = self.layout.cells(readout)
        targets = previous[None, :, :] + self.motions
        cells = np.broadcast_to(available, (len(self.actions), available.size))
        valid = self.layout.permits(cells, targets)
        following = np.where(valid[..., None], targets, previous[None, :, :])
        observed = np.column_stack((following.reshape(len(self.actions), -1), valid.all(axis=1)))
        neighborhoods = following[:, :, None, :] + np.asarray(UNIT)[None, None, :, :]
        flat = neighborhoods.reshape(len(self.actions), -1, 2)
        open_fraction = self.layout.permits(cells, flat).mean(axis=1)
        ranking = []
        for possible in self.edges:
            _, frequencies = np.unique(observed[possible], return_counts=True, axis=0)
            prevalence = frequencies / frequencies.sum()
            distinguish = 1 - float(prevalence @ prevalence)
            navigate = float((open_fraction[possible] * valid[possible].all(axis=1)).mean())
            ranking.append(distinguish + .15 * navigate)
        selected = self.rng.choice([i for i, score in enumerate(ranking) if score == max(ranking)])
        self.queries += 1
        return self.actions[selected]

    def observe(self, command, before, after, fold):
        if not self.enabled or fold != 0:
            return
        delta = (self.layout.positions(after) - self.layout.positions(before)).reshape(-1, 2)
        observed = delta.any(axis=1)
        index = self.actions.index(command)
        self.edges[index] &= np.equal(self.motions[:, observed], delta[observed]).all(axis=(1, 2))
        inferred = perfect_matching(self.edges)
        if inferred is None:
            self.enabled = False
        else:
            self.edges &= inferred.allowed


def probe(family, law, seed, layout, arm, cap):
    source = native(family, law, f"repair:{seed}")
    world = CheckedTrials(source)
    actions = tuple(action for action in world.interface.protected if action != world.interface.fallback)
    explorer = DirectedProbes(layout, actions, f"commands:{seed}", arm == "observable_disagreement")
    rows = []
    try:
        limits = (cap // 2, 3 * cap // 4, cap)
        for fold, end in enumerate(limits):
            while world.spent + 2 < end:
                before = raw(world.reset())
                for age in range(world.interface.horizon - 1):
                    if world.spent + 1 >= end:
                        break
                    action = explorer.action(before, fold)
                    _, outcome = world.step(action)
                    after = raw(outcome.observation)
                    if world.interface.horizon - age > 2:
                        continue_live = not early_exit(world.interface.horizon - age, outcome, world.interface.fixed_retreat)
                        rows.append((before, after, action, continue_live, fold))
                        explorer.observe(action, before, after, fold)
                    before = after
                    if outcome.done:
                        break
                if source.start is not None:
                    world.step(world.interface.fallback)
        if source.blocked or world.spent > cap:
            raise ValueError("command diagnostics exceeded the protected interaction limit")
    finally:
        source.close()
    evidence = tuple(np.asarray(column) for column in zip(*rows, strict=True))
    return actions, evidence, world.spent, explorer.queries


def case(law, draw, cap):
    seed = f"layout-probe:{FAMILY}:{draw}"
    source = native(FAMILY, "stationary", f"initial:{seed}")
    try:
        _, initial = collect(CheckedTrials(source), f"fit:{seed}", BUDGET.fit)
        prior = choose_raster(*initial, use_terminal=True)
        if source.blocked or source.spent != BUDGET.fit:
            raise ValueError("original motion fit used a command outside the protected catalogue")
    finally:
        source.close()
    for arm in ARMS:
        actions, evidence, spent, directed = probe(FAMILY, law, seed, prior, arm, cap)
        fitted, identified, matching = transport(prior, *evidence, actions) if prior is not None else (None, 0, False)
        score = score_policy(FAMILY, law, seed, lambda interface: DeadlineController(GuardedCoverage(fitted, interface)))
        yield dict(family=FAMILY, regime=law, draw=draw, budget=cap, arm=arm, fitted=fitted is not None,
                   matched=matching, identified=identified, charged=spent, directed=directed, **score)


def study(shard, output, smoke):
    lock()
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    regimes = ("actions",) if smoke else REGIMES
    budgets = BUDGETS[:1] if smoke else BUDGETS
    rows = [row for law, draw, cap in product(regimes, draws, budgets) for row in case(law, draw, cap)]
    cells = []
    for law, cap, arm in product(regimes, budgets, ARMS):
        group = [row for row in rows if (row["regime"], row["budget"], row["arm"]) == (law, cap, arm)]
        cells.append(dict(family=FAMILY, regime=law, budget=cap, arm=arm, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in ("fitted", "matched", "approved", "paid_loss")},
                          **{key: mean(row[key] for row in group) for key in ("identified", "charged", "directed", "value", "released")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "raster-probes.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
