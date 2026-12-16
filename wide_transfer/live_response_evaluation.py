"""Register the same end-to-end monitored repair evaluation for each new family."""

from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.continual_evaluation import EARLY, RECOVERY, TOTAL, Evaluation
from wide_transfer.core import episode
from wide_transfer.live_response_learner import ARMS, previous, restore, run
from wide_transfer.study import ALPHA_GAIN, ticket_at


ASSESSMENT_RESETS = 32
COMPARISON_ALPHA = 0.01
PRESERVE = -0.05
LIFT = 0.10


class LiveResponseEvaluation(Evaluation):
    def __init__(self, namespace, families, construct, regimes, oracle_upper=None):
        super().__init__(namespace, families, construct, regimes)
        self.oracle_upper = oracle_upper if oracle_upper is not None else lambda _family, _regime, _draw: 1.0

    def score(self, family, regime, seed, record):
        floor = self.families[family].baseline
        if record is None:
            return dict(value=floor, rank=floor, validation=floor)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            cap = world.interface.horizon + 1
            policy = restore(record, world.interface.horizon)
            values = [episode(world, world.spent + cap, policy).returned for _ in range(ASSESSMENT_RESETS)]
        finally:
            world.close()
        midpoint = ASSESSMENT_RESETS // 2
        return dict(value=mean(values), rank=mean(values[:midpoint]), validation=mean(values[midpoint:]))

    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            learned = (run(world, f"learner:{seed}", TOTAL, arm) if use_monitored
                       else previous(world, f"learner:{seed}", TOTAL))
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the monitored learner violated the registered budget or action interface")
            return learned, world.mixed_start
        finally:
            world.close()

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        learned, switch, cutoff = row["learner"], row["switch"], row["cutoff"]
        spec = self.families[family]
        stage = "initial" if regime == "stationary" else str(RECOVERY)
        learned_policy = row["checkpoints"][stage]["policy"]
        row["mechanism"].update(calibration=learned["probe_calibration"], available=learned["initial"] is not None,
                                pulse_alarm=any(switch < e["time"] <= switch + EARLY and e["stage"] == "pulse"
                                                for e in learned["alarms"]),
                                false_pulse_alarm=any(e["stage"] == "pulse" and (regime == "stationary" or e["time"] <= switch)
                                                      for e in learned["alarms"]))
        row["oracle_upper"], row["return_control"] = None, None
        if not spec.qualified:
            return row

        seed = f"{self.namespace}:{family}:{draw}"
        row["oracle_upper"] = self.oracle_upper(family, regime, draw)
        if not spec.baseline < row["oracle_upper"] <= 1:
            raise ValueError("each qualifying task needs a feasible positive oracle-gain upper bound")
        row["mechanism"]["released_after_change"] = row["checkpoints"][str(RECOVERY)]["policy"] is not None
        row["mechanism"]["selected_translation"] = any(c.get("selected") == "transport" and c["policy"] == learned_policy
                                                       and c["proof"]["bound"] > 0 for c in learned["cycles"])
        if regime != "stationary":
            old, _ = self.learn(family, regime, seed, switch, False)
            old_key = ticket_at(old["tickets"], cutoff)
            row["comparator"] = self.score(family, regime, seed, old["records"].get(old_key))["value"]
        if regime == "actions":
            control, _ = self.learn(family, regime, seed, switch, True, ARMS[0])
            control_key = ticket_at(control["tickets"], cutoff)
            if control["initial"] != learned["initial"] or control["probe_calibration"] != learned["probe_calibration"]:
                raise ValueError("matched monitor arms diverged before monitoring")
            row["return_control"] = self.score(family, regime, seed, control["records"].get(control_key))["value"]
        return row

    def aggregate(self, family, regime, rows):
        result = super().aggregate(family, regime, rows)
        if not result["qualified"]:
            return result

        floor = self.families[family].baseline
        width = 1 - floor
        stage = "initial" if regime == "stationary" else str(RECOVERY)
        values = [r["checkpoints"][stage]["value"] for r in rows]
        oracle = [r["oracle_upper"] for r in rows]
        result["oracle_fraction"] = (mean(values) - floor) / (mean(oracle) - floor)
        for target in (80, 90):
            fraction = target / 100
            length = 1 + fraction * width
            scaled = [(value - fraction * (upper - floor) + fraction * width) / length
                      for value, upper in zip(values, oracle, strict=True)]
            margin = length * lower_mean(scaled, ALPHA_GAIN / (2 * self.qualified)) - floor - fraction * width
            result.update({f"oracle_margin_{target}_lower": margin, f"oracle_{target}_pass": margin >= 0})

        def paired(control, tail):
            differences = [value - r[control] for value, r in zip(values, rows, strict=True)]
            bound = 2 * lower_mean([(delta + 1) / 2 for delta in differences], tail) - 1
            return mean(differences) / width, bound / width

        gain, lower = paired("comparator", COMPARISON_ALPHA / (self.qualified + self.comparisons))
        result.update(previous_gain=gain, previous_lower=lower, preserved=lower >= PRESERVE)
        if regime == "actions":
            gain, lower = paired("return_control", COMPARISON_ALPHA / (self.qualified + self.comparisons))
            result.update(action_monitor_gain=gain, action_monitor_lower=lower, action_monitor_pass=lower >= LIFT)
        for field in ("available", "pulse_alarm", "false_pulse_alarm", "released_after_change", "selected_translation"):
            result[field] = sum(r["mechanism"][field] for r in rows)
        result["calibration_cost"] = mean(r["mechanism"]["calibration"] for r in rows)
        return result


def assessment(cells):
    qualified = [cell for cell in cells if cell["qualified"]]
    controls = [cell for cell in cells if not cell["qualified"]]
    actions = [cell for cell in qualified if cell["regime"] == "actions"]
    joint = sum(cell["risk_pass"] and cell["oracle_80_pass"] for cell in qualified)
    mechanism = sum(cell["action_monitor_pass"] for cell in actions)
    preserved = sum(cell["preserved"] for cell in qualified)
    passed_controls = sum(cell["control_pass"] for cell in controls)
    return dict(qualifying=len(qualified), joint_pass=joint,
                oracle_90_pass=sum(cell["risk_pass"] and cell["oracle_90_pass"] for cell in qualified),
                risk_pass=sum(cell["risk_pass"] for cell in qualified), preserved=preserved, action_lift=mechanism,
                controls=len(controls), control_pass=passed_controls,
                passed=bool(qualified and actions and joint == len(qualified) and preserved == len(qualified)
                            and mechanism >= 2 and passed_controls == len(controls)))
