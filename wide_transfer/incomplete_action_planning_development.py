"""Plan during exploration while some commands remain untried."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_external_frontier import Explorer
from wide_transfer.conjunctive_exploration_development import FAMILIES, REGIMES, SHARED, Routed, early_exit, learn_rules
from wide_transfer.encoding import category
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.history_development import AnchoredExplorer
from wide_transfer.learned_readout_memory_development import DESIGNS, native, raw
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.progress_discovery_development import ProgressExplorer, discover
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.readout_policy_transfer_development import assess
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import Exploration, PortfolioFit


ARMS = ("registered", "partial", "current_frame", "factored_progress")
DRAWS = range(1060500, 1060508)
SHARDS = 4
SMOKE = 1060560
UNSEEN_PROBABILITY = .20
PRIOR_VISITS = 2
PLAN_INTERVAL = 128


class PriorVisits:
    def __init__(self, counts):
        self.counts = counts

    def __getitem__(self, key):
        return self.counts[key] + PRIOR_VISITS


class ExposureExplorer(Explorer):
    def __init__(self, actions, seed, partial):
        super().__init__(actions, seed, reward_guided=True)
        self.partial = partial
        self.unsettled = self.planned_early = self.replans = 0

    def action(self, state):
        unseen = [action for action in self.actions if self.counts[state, action] == 0]
        self.unsettled += bool(unseen)
        if not self.partial:
            return super().action(state)
        if len(unseen) == len(self.actions) or unseen and self.rng.random() < UNSEEN_PROBABILITY:
            return self.rng.choice(unseen)
        if not self.policy or self.observations - self.planned >= PLAN_INTERVAL:
            self.replan()
        selected = self.policy.get(state)
        if selected is None:
            return self.rng.choice(unseen or self.actions)
        self.planned_early += bool(unseen and self.counts[state, selected])
        return selected

    def replan(self):
        self.replans += 1
        counts = self.counts
        if self.partial:
            # Allocate the extra mass to a zero-gain terminal outcome.
            self.counts = PriorVisits(counts)
        try:
            super().replan()
        finally:
            self.counts = counts


class AnchoredExposure(AnchoredExplorer, ExposureExplorer):
    pass


class PlanningReadout(ProgressExplorer):
    def __init__(self, actions, seed, floor, arm, fields):
        super().__init__(actions, seed, floor, "relative_reward", (), {})
        self.view = arm
        self.coalesce = fields if arm == "factored_progress" else ()
        partial = arm != "registered"
        self.base = Exploration(actions, seed)
        self.base.compact = ExposureExplorer(actions, f"compact:{seed}", partial)
        self.base.anchored = AnchoredExposure(actions, f"anchored:{seed}", partial)

    def token(self, observation):
        if self.view in ("registered", "partial") or not isinstance(observation, PublicVector):
            return int(observation)
        values = raw(observation).copy()
        for index, old, new in self.coalesce:
            if values[index] == new:
                values[index] = old
        return category(values)

    def action(self, observation):
        return self.base.action(self.token(observation))

    def learn(self, observation, action, result):
        super().learn(self.token(observation), action, result._replace(observation=self.token(result.observation)))

    def replay(self, trial):
        trace = [(remaining, action, result._replace(observation=self.token(result.observation)))
                 for remaining, action, result in trial.trace]
        super().replay(replace(trial, observation=self.token(trial.observation), trace=trace))


def case(family, regime, draw):
    seed = f"incomplete-action-planning:{family}:{draw}"
    common, rules, fields = None, None, ()
    for arm in ARMS:
        source = native(family, regime, f"training:{seed}")
        ledger = PayoffObserver(source)
        try:
            world = CheckedTrials(source)
            actions = tuple(action for action in world.interface.protected if action != world.interface.fallback)
            fit = PortfolioFit(world.interface, f"fit:{seed}", ledger.floor)
            fit.advance(world, SHARED, SHARED)
            identity = probe_digest(fit.trials)
            if common is None:
                common = identity
                fields = discover(fit.trials)
                rules = learn_rules(fit.trials, actions, ledger.floor)
            elif identity != common:
                raise ValueError("the planning comparison changed the common fit")
            start = len(fit.trials)
            continuation = PlanningReadout(actions, f"continuation:{seed}", ledger.floor, arm, fields)
            for trial in fit.trials:
                continuation.replay(trial)
            fit.explore = continuation
            routed = Routed(world, rules, actions, "conjunctions", seed)
            fit.advance(routed, BUDGET.fit, BUDGET.fit - SHARED)
            bank = build_bank(fit)
            if source.blocked or world.spent != BUDGET.fit:
                raise ValueError("exploration exceeded its protected catalogue or budget")
        finally:
            source.close()
        screening = native(family, regime, f"screen:{seed}")
        try:
            choice, _ = screen(CheckedTrials(screening), bank, BUDGET.screen, BUDGET)
            if screening.blocked:
                raise ValueError("screening left the protected catalogue")
        finally:
            screening.close()
        assessments = assess(family, seed, bank[choice].record(), "full" if regime == "stationary" else "masked", (), [])
        assessments["paid_loss"] |= any(p.reward < ledger.floor for p in ledger.paid)
        trials = fit.trials[start:]
        failures = sum(bool(t.trace and t.trace[-1][1] != world.interface.fallback
                            and early_exit(t.trace[-1][0], t.trace[-1][2], ledger.floor)) for t in trials)
        models = (continuation.base.compact, continuation.base.anchored)
        counters = {name: sum(getattr(model, name) for model in models) for name in ("unsettled", "planned_early", "replans")}
        yield dict(family=family, regime=regime, draw=draw, arm=arm, common_hash=common, directions=len(fields),
                   rerouted=routed.rerouted, failures=failures, trials=len(trials), selected=choice,
                   mean_length=mean(len(t.trace) for t in trials), positive=sum(t.returned > ledger.floor for t in trials),
                   **counters, **assessments)


def study(family, shard, output, smoke):
    DESIGNS[family].lock()
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    modes = ("stationary",) if smoke else REGIMES
    rows = [row for draw, regime in product(draws, modes) for row in case(family, regime, draw)]
    cells = []
    for regime, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (regime, arm)]
        cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                          **{key: sum(row[key] for row in group) for key in
                             ("approved", "paid_loss", "trials", "failures", "positive", "unsettled", "planned_early", "replans")},
                          **{key: mean(row[key] for row in group) for key in
                             ("value", "released", "rerouted", "directions", "mean_length")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "incomplete-action-planning.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
