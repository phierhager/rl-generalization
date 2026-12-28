"""Measure recertified gain relative to the current reference after a reversal."""

from random import Random
from statistics import mean

from wide_transfer.bank_repair_transfer import ARMS, run
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import RECOVERY, SAMPLE_OFFSETS, SWITCH
from wide_transfer.relative_monitor_evaluation import Evaluation as ComparativeEvaluation, REVERSAL_MARGIN
from wide_transfer.relative_monitor_transfer import ARMS as COMPARATIVE_ARMS
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.study import ALPHA_GAIN
from wide_transfer.triggered_audit_transfer import PHASES


RECOVERY_ADVANTAGE = .025


class Evaluation(ComparativeEvaluation):
    def case(self, family, regime, draw):
        seed = f"{self.namespace}:{family}:{draw}"
        switch = Random(f"change:{seed}").randint(*SWITCH)
        clocks = (switch + Random(f"sample:{seed}").randrange(*SAMPLE_OFFSETS), switch + RECOVERY)
        arms = {}
        for arm in ARMS:
            native = self.construct(family, regime, switch, f"training:{seed}")
            try:
                arms[arm] = run(native, self.reference(native), seed, self.enforced_floor(family, regime), arm,
                                lambda trial: self.raw_return(native, trial))
            finally:
                native.close()
        row = dict(family=family, regime=regime, draw=draw, switch=switch, clocks=clocks, arms=arms)
        if any(arm["refused"] for arm in arms.values()):
            return row
        baseline = self.assess(family, regime, seed)
        witness = self.assess(family, regime, seed, is_witness=True)["value"]
        cache = {None: baseline}

        def assess(plan):
            if plan not in cache:
                cache[plan] = self.assess(family, regime, seed, plan)
            return cache[plan]

        old = arms[ARMS[0]]["initial"]
        prior = self.assess(family, "stationary", seed, old)["value"] if old is not None else None
        current = assess(old)["value"] if old is not None else None
        reversal = bool(old is not None and current >= prior and baseline["value"] - current >= REVERSAL_MARGIN)
        for arm in arms.values():
            outcomes = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                plan = live_at(arm["timeline"], clock)
                outcomes[phase] = dict(active=plan is not None, **assess(plan))
            arm["scores"] = outcomes
        return dict(row, baseline=baseline, witness=witness, incumbent_prior=prior, incumbent_current=current,
                    nonfalling_reversal=reversal)

    def aggregate(self, family, regime, rows):
        translated = [dict(row, arms=dict(zip(COMPARATIVE_ARMS, (row["arms"][arm] for arm in ARMS), strict=True))) for row in rows]
        cells = super().aggregate(family, regime, translated)
        if not self.families[family].qualified:
            return cells
        tail = ALPHA_GAIN / (6 * len(ARMS) * len(PHASES) * self.qualifying)
        baseline = [row["baseline"]["value"] for row in rows]
        witnesses = [row["witness"] for row in rows]
        feasible = paired_lower([witness - reference for witness, reference in zip(witnesses, baseline, strict=True)], tail)
        for cell in cells:
            arm = ARMS[COMPARATIVE_ARMS.index(cell["arm"])]
            phase = cell["phase"]
            records = [row["arms"][arm] for row in rows]
            values = [record["scores"][phase]["value"] for record in records]
            limits = [row["clocks"][PHASES.index(phase)] for row in rows]
            repairs = [record["repair"] for row, record, limit in zip(rows, records, limits, strict=True)
                       if record["repair"] is not None and row["switch"] <= record["repair"]["start"]
                       and record["repair"]["finish"] <= limit and record["alarms"][0]["cause"] == "relative"]
            admitted = [repair for repair in repairs if repair["approved"]]
            selection = [repair["selection"] for repair in repairs if repair["selection"] is not None]
            cell.update(arm=arm, current_gain_lower=paired_lower([value - b for value, b in zip(values, baseline, strict=True)], tail),
                        current_feasible_gain_lower=feasible, reversal_repair_attempts=len(repairs), reversal_recertifications=len(admitted),
                        compound_recertifications=sum(len(repair["proposed"]) > 1 for repair in admitted),
                        average_screen_episodes=mean(result["episodes"] for result in selection) if selection else None)
            for target in (80, 90):
                ratio = target / 100
                bound = paired_lower([value - b - ratio * (1. - b) for value, b in zip(values, baseline, strict=True)], tail)
                deficit = paired_lower([ratio * (w - b) - (value - b)
                                        for value, b, w in zip(values, baseline, witnesses, strict=True)], tail)
                cell[f"oracle_{target}"] = feasible > 0 and bound >= 0.
                cell[f"oracle_{target}_shortfall"] = feasible > 0 and deficit > 0.
        return cells


def verdict(cells):
    controls = [row for row in cells if not row["qualified"]]
    primary = [row for row in cells if row["qualified"] and row["arm"] == ARMS[1]]
    groups = {(row["family"], row["regime"]) for row in primary}
    joint = {target: sum(all(row["risk_pass"] and row[f"oracle_{target}"] for row in primary
                             if (row["family"], row["regime"]) == group) for group in groups) for target in (80, 90)}
    final = [row for row in primary if row["phase"] == "final"]
    stationary = [row for row in final if row["regime"] == "stationary"]
    safety = sum(row["false_alarm_upper"] <= .05 for row in stationary)
    preservation = sum(row["paired_lower"] >= -.05 for row in final)
    recovered = {row["family"] for row in primary if row["phase"] == "sampled" and row["regime"] != "stationary"
                 and row["reversal_recertifications"] > 0 and row["risk_pass"]
                 and min(row["current_gain_lower"], row["paired_lower"]) >= RECOVERY_ADVANTAGE}
    refused = sum(row["control_pass"] for row in controls)
    component = len(recovered) >= 2 and safety == len(stationary) and preservation == len(final) and refused == len(controls) == 2
    return dict(conditions=len(groups), joint_80=joint[80], joint_90=joint[90], component_pass=component,
                recovery_advantage_families=len(recovered), final_preservation=preservation, stationary_false_alarm_pass=safety,
                control_pass=refused, controls=len(controls), passed=component and joint[80] == len(groups))
