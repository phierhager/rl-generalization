"""Assess the frozen feedback bank with the same release and repair tests."""

from statistics import mean

from wide_transfer.certified_marker_memory import MarkerMemoryFit, feedback_kind, restore
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS, LIFT, LiveResponseEvaluation, assessment as monitored_assessment
from wide_transfer.live_response_learner import ARMS, run as sealed_run
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.public_readout_development import expose_public


class FeedbackEvaluation(LiveResponseEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            learner_seed = f"learner:{seed}"
            if use_monitored:
                result = with_memory(world, learner_seed, TOTAL, MarkerMemoryFit, restore, arm)
            else:
                result = sealed_run(world, learner_seed, TOTAL, ARMS[1])
            if result["spent"] != TOTAL or result["blocked"]:
                raise ValueError("the registered feedback learner exceeded the protected action or time budget")
            return result, world.mixed_start
        finally:
            world.close()

    def score(self, family, regime, seed, record):
        if record is None:
            floor = self.families[family].baseline
            return dict(value=floor, rank=floor, validation=floor)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            if world.interface.features:
                expose_public(world)
            cap = world.interface.horizon + 1
            policy = restore(record, world.interface.horizon)
            returns = [episode(world, world.spent + cap, policy).returned for _ in range(ASSESSMENT_RESETS)]
        finally:
            world.close()
        middle = ASSESSMENT_RESETS // 2
        return dict(value=mean(returns), rank=mean(returns[:middle]), validation=mean(returns[middle:]))

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        learned = row["learner"]
        stationary = regime == "stationary"
        stop = BUDGET.initial if stationary else row["cutoff"]
        key = row["checkpoints"]["initial" if stationary else str(RECOVERY)]["policy"]
        banks = [cycle.get("bank", {}) for cycle in learned["cycles"] if cycle["finish"] <= stop]
        row["mechanism"].update(marker_offered=any("marker_feedback" in bank for bank in banks),
                                memory_offered=any("success_memory" in bank for bank in banks),
                                feedback_live=feedback_kind(learned["records"].get(key)))
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if cell["qualified"]:
            fields = [row["mechanism"] for row in rows]
            cell.update(marker_offered=sum(x["marker_offered"] for x in fields), memory_offered=sum(x["memory_offered"] for x in fields),
                        marker_live=sum(x["feedback_live"] == "markers" for x in fields),
                        memory_live=sum(x["feedback_live"] == "raw" for x in fields))
            cell["feedback_gain_pass"] = cell["previous_lower"] >= LIFT and (cell["marker_live"] + cell["memory_live"] > 0)
        return cell


def assessment(cells):
    result = monitored_assessment(cells)
    gain_families = {cell["family"] for cell in cells if cell.get("feedback_gain_pass")}
    result["feedback_lift_families"] = len(gain_families)
    result["passed"] = result["passed"] and len(gain_families) >= 2
    return result
