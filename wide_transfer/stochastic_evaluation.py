"""Compare checked stochastic renewal with the full categorical comparator."""

from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.continual_evaluation import RECOVERY, TOTAL, verdict
from wide_transfer.core import episode
from wide_transfer.spatial_evaluation import SpatialEvaluation
from wide_transfer.stochastic_controller import restore, stochastic
from wide_transfer.stochastic_decisions import run
from wide_transfer.structured_evaluation import StructuredEvaluation
from wide_transfer.study import ticket_at


MATCHED = ("stationary", "dynamics", "actions")
ALPHA_COMPARISON = 0.01
PRESERVE = -0.05


class StochasticEvaluation(SpatialEvaluation):
    def score(self, family, regime, seed, record):
        if not stochastic(record):
            return super().score(family, regime, seed, record)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            horizon = world.interface.horizon
            policy = restore(record, horizon)
            values = [episode(world, world.spent + horizon + 1, policy).returned for _ in range(32)]
        finally:
            world.close()
        return dict(value=mean(values), rank=mean(values[:16]), validation=mean(values[16:]))

    def learn(self, family, regime, seed, switch, use_stochastic):
        if not use_stochastic:
            return super().learn(family, regime, seed, switch, True)
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            learned = run(world, f"learner:{seed}", TOTAL)
            mixed = world.mixed_start
        finally:
            world.close()
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("a registered run violated the action or interaction budget")
        return learned, mixed

    def case(self, family, regime, draw):
        row = StructuredEvaluation.case(self, family, regime, draw)
        learned = row["learner"]
        switch, cutoff = row["switch"], row["cutoff"]
        relevant = [cycle for cycle in learned["cycles"] if cycle.get("bank") and cycle["finish"] <= cutoff]
        primary = "initial" if regime == "stationary" else str(RECOVERY)
        key = row["checkpoints"][primary]["policy"]
        row["mechanism"].update(initial_responses=bool(relevant and "response_set" in relevant[0]["bank"]),
                                certified_responses=stochastic(learned["records"].get(key)),
                                fresh_response_fit=any(cycle["start"] >= switch and "response_set" in cycle["bank"]
                                                       for cycle in relevant),
                                frequency_alarm=any(event["stage"] == "response_frequency" and switch < event["time"] <= cutoff
                                                    for event in learned["alarms"]),
                                remap_proposed=any(cycle["start"] >= switch and "response_rekey" in cycle["bank"]
                                                   for cycle in relevant),
                                remap_released=any(cycle["start"] >= switch and cycle["selected"] == "response_rekey"
                                                   and cycle["proof"]["bound"] > 0 for cycle in relevant))
        if self.families[family].qualified and regime in MATCHED[1:]:
            seed = f"{self.namespace}:{family}:{draw}"
            control, _ = self.learn(family, regime, seed, switch, False)
            released = ticket_at(control["tickets"], cutoff)
            row["comparator"] = self.score(family, regime, seed, control["records"].get(released))["value"]
        return row

    def aggregate(self, family, regime, rows):
        result = StructuredEvaluation.aggregate(self, family, regime, rows)
        fields = ("initial_responses", "certified_responses", "fresh_response_fit", "frequency_alarm", "remap_proposed", "remap_released")
        result.update({key: sum(row["mechanism"][key] for row in rows) for key in fields})
        if not result["qualified"] or regime not in MATCHED:
            return result
        if regime != "stationary":
            base = self.families[family].baseline
            values = [row["checkpoints"][str(RECOVERY)]["value"] for row in rows]
            comparators = [row["comparator"] for row in rows]
            differences = [(new - old + 1) / 2 for new, old in zip(values, comparators, strict=True)]
            lower = (2 * lower_mean(differences, ALPHA_COMPARISON / self.comparisons) - 1) / (1 - base)
            result.update(comparator_fraction=(mean(comparators) - base) / (1 - base),
                          delta=(mean(values) - mean(comparators)) / (1 - base), delta_lower=lower, delta_pass=lower >= 0.10)
        result["preserved"] = result["delta_lower"] >= PRESERVE
        return result


def assessment(cells):
    result = verdict(cells)
    families = {row["family"] for row in cells if row["qualified"]}
    matched = {(row["family"], row["regime"]): row for row in cells if row["qualified"] and row["regime"] in MATCHED}
    if set(matched) != {(family, regime) for family in families for regime in MATCHED}:
        raise ValueError("paired comparison cells are incomplete")
    effects = sum(row["delta_pass"] for (_, regime), row in matched.items() if regime != "stationary")
    retained = sum(row["preserved"] for row in matched.values())
    result.update(matched_cells=len(matched), change_effect_cells=effects, preserved_cells=retained)
    result["passed"] = result["passed"] and effects > 0 and retained == len(matched)
    return result
