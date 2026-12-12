"""Evaluate repair of decision-relevant command meanings on new native families."""

from statistics import mean

from wide_transfer.available_feedback_evaluation import AvailableFeedbackEvaluation
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_partial_repair_development import monitored, restore_repair, uses_identified_repair
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS, LIFT, assessment as monitored_assessment
from wide_transfer.live_response_learner import ARMS as MONITORS
from wide_transfer.public_readout_development import expose_public


NAMESPACE = "external-partial-action-repair"
QUALIFICATION_DRAWS = range(1052000, 1052256)
WITNESS_DRAWS = range(1052300, 1052364)
ENGINEERING_DRAW = 1052400


class PartialRepairEvaluation(AvailableFeedbackEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=MONITORS[1]):
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            choice = "identified_decisions" if use_monitored else "matched_pulse"
            learned = monitored(world, f"learner:{seed}", choice, monitor_arm=arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the frozen partial repair learner violated the protected budget")
            return learned, world.mixed_start
        finally:
            world.close()

    def score(self, family, regime, seed, record):
        floor = self.families[family].baseline
        if record is None:
            return dict(value=floor, rank=floor, validation=floor, floor_dependent=0, shadow_value=floor)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            if world.interface.features:
                expose_public(world)
            horizon, fallback = world.interface.horizon, world.interface.fallback
            policy = restore_repair(record, horizon)
            payouts, shadow = [], []
            floor_dependent = 0
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                _, action, result = trial.trace[-1]
                marked = action != fallback and result.done and result.reward == floor
                floor_dependent += marked
                payouts.append(trial.returned)
                shadow.append(0.0 if marked else trial.returned)
            if world.blocked:
                raise ValueError("the assessed partial translation left the registered action catalogue")
        finally:
            world.close()
        middle = ASSESSMENT_RESETS // 2
        return dict(value=mean(payouts), rank=mean(payouts[:middle]), validation=mean(payouts[middle:]),
                    floor_dependent=floor_dependent, shadow_value=mean(shadow))

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        if self.families[family].qualified:
            learner = row["learner"]
            recovery = row["checkpoints"][str(RECOVERY)]["policy"]
            current = learner["records"].get(recovery)
            repairs = [cycle for cycle in learner["cycles"] if cycle.get("bank")
                       and row["switch"] <= cycle["start"] <= cycle["finish"] <= row["cutoff"]]
            attempted = [cycle for cycle in repairs if cycle.get("identified", 0) > 0]
            row["mechanism"].update(context_repair=bool(attempted), identified_repair_live=uses_identified_repair(current),
                                    identified_commands=max((c["identified"] for c in attempted), default=0),
                                    context_probes=sum(c.get("probe_interactions", 0) for c in repairs))
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if cell["qualified"]:
            mechanisms = [row["mechanism"] for row in rows]
            for field in ("context_repair", "identified_repair_live"):
                cell[field] = sum(item[field] for item in mechanisms)
            for field in ("identified_commands", "context_probes"):
                cell[field] = mean(item[field] for item in mechanisms)
            cell.pop("availability_gain_pass")
            cell["identified_repair_gain_pass"] = (cell["previous_lower"] >= LIFT and cell["identified_repair_live"] > 0
                                                   and regime == "actions")
        return cell


def assessment(cells):
    base = monitored_assessment(cells)
    lift_families = len({row["family"] for row in cells if row.get("identified_repair_gain_pass")})
    return dict(base, repair_lift_families=lift_families, passed=base["passed"] and lift_families >= 2)
