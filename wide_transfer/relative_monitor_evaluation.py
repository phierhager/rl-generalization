"""Measure comparative loss detection and gain after a hidden objective change."""

from random import Random
from statistics import mean

from wide_transfer.hazard_screen_evaluation import verdict as paired_verdict
from wide_transfer.hazard_screen_transfer import ARMS as PAIRED_ARMS
from wide_transfer.localized_repair_evaluation import Evaluation as RepairEvaluation
from wide_transfer.localized_repair_transfer import ARMS as REPAIR_ARMS
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY, RECOVERY, SAMPLE_OFFSETS, SWITCH
from wide_transfer.relative_monitor_transfer import ARMS, run
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.triggered_audit_transfer import PHASES


EARLY_DELAY = 12288
DETECTION_ADVANTAGE = .10
REVERSAL_MARGIN = .04


class Evaluation(RepairEvaluation):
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

        incumbent = arms[ARMS[0]]["initial"]
        prior = self.assess(family, "stationary", seed, incumbent)["value"] if incumbent is not None else None
        current = assess(incumbent)["value"] if incumbent is not None else None
        visible = bool(incumbent is not None and current >= prior and baseline["value"] - current >= REVERSAL_MARGIN)
        for arm in arms.values():
            outcomes = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                plan = live_at(arm["timeline"], clock)
                outcomes[phase] = dict(active=plan is not None, **assess(plan))
            arm["scores"] = outcomes
        return dict(row, baseline=baseline, witness=witness, incumbent_prior=prior, incumbent_current=current,
                    nonfalling_reversal=visible)

    def aggregate(self, family, regime, rows):
        aligned = [dict(row, arms=dict(zip(REPAIR_ARMS, (row["arms"][arm] for arm in ARMS), strict=True))) for row in rows]
        cells = super().aggregate(family, regime, aligned)
        if not self.families[family].qualified:
            return cells
        early = {arm: [regime != "stationary" and row["nonfalling_reversal"] and any(
            row["switch"] <= event["time"] <= row["switch"] + EARLY_DELAY for event in row["arms"][arm]["alarms"])
                      for row in rows] for arm in ARMS}
        deltas = [int(treatment) - int(control) for control, treatment in zip(*early.values(), strict=True)]
        tail = .005 / self.qualifying
        for cell in cells:
            arm = ARMS[REPAIR_ARMS.index(cell["arm"])]
            records = [row["arms"][arm] for row in rows]
            comparisons = [record["scores"][cell["phase"]]["value"] - row["baseline"]["value"]
                           for record, row in zip(records, rows, strict=True)]
            phase = PHASES.index(cell["phase"])
            cell.update(arm=arm, reversal_draws=sum(row["nonfalling_reversal"] for row in rows),
                        prompt_reversal_alarms=sum(early[arm]), prompt_advantage=mean(deltas) if arm == ARMS[1] else None,
                        prompt_lower=paired_lower(deltas, tail) if arm == ARMS[1] else None,
                        above_reference=mean(comparisons), offered_operational_gain=LIVE_PROBABILITY * mean(comparisons),
                        below_reference_draws=sum(delta < -REVERSAL_MARGIN for delta in comparisons),
                        comparative_alarms=sum(any(event["cause"] == "relative" and event["time"] <= row["clocks"][phase]
                                                   for event in record["alarms"])
                                               for record, row in zip(records, rows, strict=True)),
                        paired_reference_episodes=sum(record["paired_reference_episodes"] for record in records))
        return cells


def verdict(cells):
    aligned = [dict(row, arm=PAIRED_ARMS[ARMS.index(row["arm"])]) if row["qualified"] else row for row in cells]
    result = paired_verdict(aligned)
    target = [row for row in cells if row["qualified"] and row["arm"] == ARMS[1] and row["phase"] == "final"]
    stationary = [row for row in target if row["regime"] == "stationary"]
    alarm_pass = sum(row["false_alarm_upper"] <= .05 for row in stationary)
    advantages = {row["family"] for row in target if row["prompt_lower"] >= DETECTION_ADVANTAGE}
    return dict(result, prompt_advantage_families=len(advantages), stationary_false_alarm_pass=alarm_pass,
                passed=result["passed"] and len(advantages) >= 2 and alarm_pass == len(stationary))
