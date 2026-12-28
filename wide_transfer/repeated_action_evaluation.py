"""Evaluate persistent proposals against the same learner without their probe bank."""

from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.continual_evaluation import RECOVERY, TOTAL, verdict
from wide_transfer.repeated_action_fit import RepeatedActionFit, repeated
from wide_transfer.structured_decisions import run
from wide_transfer.structured_evaluation import StructuredEvaluation
from wide_transfer.structured_fit import StructuredFit
from wide_transfer.study import ticket_at


MATCHED = ("stationary", "actions")
ALPHA_COMPARISON = 0.01
PRESERVE = -0.05


class RepeatedActionEvaluation(StructuredEvaluation):
    def __init__(self, namespace, families, construct, regimes):
        super().__init__(namespace, families, construct, regimes)
        self.comparisons *= len(MATCHED)

    def learn(self, family, regime, seed, switch, use_repetition):
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            fit = RepeatedActionFit if use_repetition else StructuredFit
            learned = run(world, f"learner:{seed}", TOTAL, fit_factory=fit)
            mixed = world.mixed_start
        finally:
            world.close()
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("a registered run violated the action or interaction budget")
        return learned, mixed

    def case(self, family, regime, draw):
        result = super().case(family, regime, draw)
        learned = result["learner"]
        relevant = [cycle for cycle in learned["cycles"] if cycle.get("bank") and cycle["finish"] <= result["cutoff"]]
        primary = "initial" if regime == "stationary" else str(RECOVERY)
        key = result["checkpoints"][primary]["policy"]
        result["mechanism"].update(initial_repetition=bool(relevant and "repeated_action" in relevant[0]["bank"]),
                                   proposed_repetition=any("repeated_action" in cycle["bank"] for cycle in relevant),
                                   certified_repetition=repeated(learned["records"].get(key)))
        if self.families[family].qualified and regime == "actions":
            seed = f"{self.namespace}:{family}:{draw}"
            control, _ = self.learn(family, regime, seed, result["switch"], False)
            release = ticket_at(control["tickets"], result["cutoff"])
            result["comparator"] = self.score(family, regime, seed, control["records"].get(release))["value"]
        return result

    def aggregate(self, family, regime, rows):
        result = super().aggregate(family, regime, rows)
        for field in ("initial_repetition", "proposed_repetition", "certified_repetition"):
            result[field] = sum(row["mechanism"][field] for row in rows)
        if result["qualified"] and regime == "actions":
            base = self.families[family].baseline
            values = [row["checkpoints"][str(RECOVERY)]["value"] for row in rows]
            reference = [row["comparator"] for row in rows]
            differences = [actual - old for actual, old in zip(values, reference, strict=True)]
            bound = 2 * lower_mean([(delta + 1) / 2 for delta in differences], ALPHA_COMPARISON / self.comparisons) - 1
            result.update(comparator_fraction=(mean(reference) - base) / (1 - base), delta=mean(differences) / (1 - base),
                          delta_lower=bound / (1 - base), delta_pass=bound >= 0.10 * (1 - base))
        if result["qualified"] and regime in MATCHED:
            result["preserved"] = result["delta_lower"] >= PRESERVE
        return result


def assessment(cells):
    result = verdict(cells)
    groups = {row["family"] for row in cells if row["qualified"]}
    matched = {(row["family"], row["regime"]): row for row in cells if row["qualified"] and row["regime"] in MATCHED}
    if set(matched) != {(family, regime) for family in groups for regime in MATCHED}:
        raise ValueError("paired comparison cells are incomplete")
    both = sum(all(matched[family, regime]["delta_pass"] for regime in MATCHED) for family in groups)
    preserved = sum(row["preserved"] for row in matched.values())
    result.update(matched_cells=len(matched), passed_both=both, preserved_cells=preserved)
    result["passed"] = result["passed"] and both > 0 and preserved == len(matched)
    return result
