"""Evaluate goal-relative proposals against identical raw-observation control."""

from statistics import mean

from wide_transfer.continual_evaluation import Evaluation, RECOVERY, TOTAL, verdict
from wide_transfer.core import episode
from wide_transfer.structured_decisions import run
from wide_transfer.structured_fit import StructuredFit, restore
from wide_transfer.transport_learner import used_actions
from wide_transfer.typed_portfolio import PortfolioFit


def uses_goal_view(record):
    if not record:
        return False
    wrapped = record.get("deadline") or record.get("transport")
    return "goal_view" in record or uses_goal_view(wrapped)


class StructuredEvaluation(Evaluation):
    def score(self, family, regime, seed, record):
        base = self.families[family].baseline
        if record is None or not used_actions(record):
            return dict(value=base, rank=base, validation=base)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            horizon = world.interface.horizon
            policy = restore(record, horizon)
            values = [episode(world, world.spent + horizon + 1, policy).returned for _ in range(32)]
        finally:
            world.close()
        return dict(value=mean(values), rank=mean(values[:16]), validation=mean(values[16:]))

    def learn(self, family, regime, seed, switch, learn_incumbent):
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            factory = StructuredFit if learn_incumbent else PortfolioFit
            learned = run(world, f"learner:{seed}", TOTAL, fit_factory=factory)
            mixed = world.mixed_start
        finally:
            world.close()
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("a registered run violated the action or interaction budget")
        return learned, mixed

    def case(self, family, regime, draw):
        result = super().case(family, regime, draw)
        learned = result["learner"]
        cycles = learned["cycles"]
        checkpoint = "initial" if regime == "stationary" else str(RECOVERY)
        key = result["checkpoints"][checkpoint]["policy"]
        relevant = [cycle for cycle in cycles if cycle.get("bank") and cycle["finish"] <= result["cutoff"]]
        result["mechanism"].update(initial_goal_view=bool(cycles and "goal_view" in cycles[0].get("bank", {})),
                                   proposed_goal_view=any("goal_view" in cycle["bank"] for cycle in relevant),
                                   certified_goal_view=uses_goal_view(learned["records"].get(key)))
        return result

    def aggregate(self, family, regime, rows):
        result = super().aggregate(family, regime, rows)
        for field in ("initial_goal_view", "proposed_goal_view", "certified_goal_view"):
            result[field] = sum(row["mechanism"][field] for row in rows)
        return result


def assessment(cells, spatial_families):
    result = verdict(cells)
    spatial = [row for row in cells if row["family"] in spatial_families and row["regime"] == "stationary"]
    if not spatial or {row["family"] for row in spatial} != set(spatial_families):
        raise ValueError("a registered spatial family is missing its comparison")
    result["spatial_comparisons"] = len(spatial)
    result["spatial_delta_pass"] = sum(row["delta_pass"] for row in spatial)
    result["passed"] = result["passed"] and result["spatial_delta_pass"] == len(spatial)
    return result
