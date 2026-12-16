"""Assess categorical composition against the frozen eighth-cycle learner."""

from functools import partial
from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.continual_evaluation import RECOVERY, TOTAL, verdict
from wide_transfer.core import episode
from wide_transfer.repeated_action_fit import RepeatedActionFit
from wide_transfer.spatial_controller import restore, spatial
from wide_transfer.spatial_fit import SpatialFit
from wide_transfer.structured_decisions import run
from wide_transfer.structured_evaluation import StructuredEvaluation
from wide_transfer.study import ticket_at


MATCHED = ("stationary", "objective", "actions")
ALPHA_COMPARISON = 0.01
PRESERVE = -0.05


class SpatialEvaluation(StructuredEvaluation):
    def __init__(self, namespace, families, construct, regimes):
        super().__init__(namespace, families, construct, regimes)
        self.comparisons *= len(MATCHED)

    def score(self, family, regime, seed, record):
        if not spatial(record):
            return super().score(family, regime, seed, record)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            horizon = world.interface.horizon
            policy = restore(record, horizon)
            trials = [episode(world, world.spent + horizon + 1, policy) for _ in range(32)]
            values = [trial.returned for trial in trials]
        finally:
            world.close()
        return dict(value=mean(values), rank=mean(values[:16]), validation=mean(values[16:]),
                    response_alarms=sum(trial.alarm is not None and not trial.alarm[1] for trial in trials),
                    goal_alarms=sum(trial.alarm is not None and trial.alarm[1] for trial in trials))

    def learn(self, family, regime, seed, switch, use_spatial):
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            factory = partial(SpatialFit, previous={}) if use_spatial else RepeatedActionFit
            trained = run(world, f"learner:{seed}", TOTAL, fit_factory=factory)
            mixed = world.mixed_start
        finally:
            world.close()
        if trained["spent"] != TOTAL or trained["blocked"]:
            raise ValueError("a registered run violated the action or interaction budget")
        return trained, mixed

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        trained, cutoff = row["learner"], row["cutoff"]
        relevant = [cycle for cycle in trained["cycles"] if cycle.get("bank") and cycle["finish"] <= cutoff]
        primary = "initial" if regime == "stationary" else str(RECOVERY)
        record = trained["records"].get(row["checkpoints"][primary]["policy"])
        measure = row["mechanism"]
        measure.update(initial_spatial=bool(relevant and "spatial" in relevant[0]["bank"]),
                       proposed_spatial=any("spatial" in cycle["bank"] for cycle in relevant),
                       certified_spatial=spatial(record),
                       fresh_spatial=any(cycle["start"] >= row["switch"] and cycle["proof"]["bound"] > 0
                                         and spatial(trained["records"].get(cycle["policy"])) for cycle in relevant),
                       guard_alarm=any(event["stage"] == "guard" and row["switch"] < event["time"] <= cutoff
                                       for event in trained["alarms"]))
        if self.families[family].qualified and regime in MATCHED[1:]:
            seed = f"{self.namespace}:{family}:{draw}"
            control, _ = self.learn(family, regime, seed, row["switch"], False)
            key = ticket_at(control["tickets"], cutoff)
            row["comparator"] = self.score(family, regime, seed, control["records"].get(key))["value"]
        return row

    def aggregate(self, family, regime, rows):
        result = super().aggregate(family, regime, rows)
        for field in ("initial_spatial", "proposed_spatial", "certified_spatial", "fresh_spatial", "guard_alarm"):
            result[field] = sum(row["mechanism"][field] for row in rows)
        if not result["qualified"] or regime not in MATCHED:
            return result
        if regime != "stationary":
            floor = self.families[family].baseline
            values = [row["checkpoints"][str(RECOVERY)]["value"] for row in rows]
            reference = [row["comparator"] for row in rows]
            differences = [(value - control + 1) / 2 for value, control in zip(values, reference, strict=True)]
            bound = (2 * lower_mean(differences, ALPHA_COMPARISON / self.comparisons) - 1) / (1 - floor)
            result.update(comparator_fraction=(mean(reference) - floor) / (1 - floor),
                          delta=(mean(values) - mean(reference)) / (1 - floor), delta_lower=bound, delta_pass=bound >= 0.10)
        result["preserved"] = result["delta_lower"] >= PRESERVE
        return result


def assessment(cells):
    result = verdict(cells)
    families = {row["family"] for row in cells if row["qualified"]}
    matched = {(row["family"], row["regime"]): row for row in cells if row["qualified"] and row["regime"] in MATCHED}
    if set(matched) != {(family, regime) for family in families for regime in MATCHED}:
        raise ValueError("paired comparison cells are incomplete")
    paired = sum(matched[family, "stationary"]["delta_pass"]
                 and any(matched[family, regime]["delta_pass"] for regime in MATCHED[1:]) for family in families)
    preserved = sum(row["preserved"] for row in matched.values())
    result.update(matched_cells=len(matched), paired_families=paired, preserved_cells=preserved)
    result["passed"] = result["passed"] and paired > 0 and preserved == len(matched)
    return result
