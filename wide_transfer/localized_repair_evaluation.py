"""Compare blind single-decision backoff with a localized two-decision repair."""

from random import Random
from statistics import mean

from wide_transfer.hazard_screen_evaluation import verdict as paired_verdict
from wide_transfer.hazard_screen_transfer import ARMS as PAIRED_ARMS
from wide_transfer.localized_repair_transfer import ARMS, run
from wide_transfer.monitored_composition_evaluation import Evaluation as MonitoredEvaluation, live_at
from wide_transfer.monitored_composition_transfer import ARMS as MONITOR_ARMS, LIVE_PROBABILITY, RECOVERY, SAMPLE_OFFSETS, SWITCH
from wide_transfer.role_averaged_harm import upper_harm
from wide_transfer.study import ALPHA_HARM
from wide_transfer.triggered_audit_transfer import PHASES


class Evaluation(MonitoredEvaluation):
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
        if any(result["refused"] for result in arms.values()):
            return row
        baseline = self.assess(family, regime, seed)
        witness = self.assess(family, regime, seed, is_witness=True)["value"]
        cache = {None: baseline}
        for result in arms.values():
            scores = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                plan = live_at(result["timeline"], clock)
                if plan not in cache:
                    cache[plan] = self.assess(family, regime, seed, plan)
                scores[phase] = dict(active=plan is not None, **cache[plan])
            result["scores"] = scores
        return dict(row, baseline=baseline, witness=witness)

    def aggregate(self, family, regime, rows):
        aligned = [dict(row, arms={old: row["arms"][arm] for old, arm in zip(MONITOR_ARMS, ARMS, strict=True)}) for row in rows]
        cells = super().aggregate(family, regime, aligned)
        if not self.families[family].qualified:
            return cells
        tail = ALPHA_HARM / (5 * len(ARMS) * len(PHASES) * self.qualifying)
        for cell in cells:
            arm = ARMS[MONITOR_ARMS.index(cell["arm"])]
            phase = PHASES.index(cell["phase"])
            limits = [row["clocks"][phase] for row in rows]
            records = [row["arms"][arm] for row in rows]
            raw_events = [sum(event["cause"] == "raw_loss" and event["time"] <= clock for event in record["alarms"])
                          for clock, record in zip(limits, records, strict=True)]
            harm = upper_harm(raw_events, LIVE_PROBABILITY, 2, tail)
            repairs = [record["repair"] for clock, record in zip(limits, records, strict=True)
                       if record["repair"] is not None and record["repair"]["finish"] <= clock]
            earned = [record for record in repairs if record["approved"]]
            selected = [record for record in earned if len(record["proposed"]) > 1]
            other_bounds = (cell["risk_upper"], cell["conditional_upper"], cell["paid_upper"])
            cell.update(arm=arm, role_averaged_operational_harm=harm.mean, role_averaged_operational_harm_upper=harm.upper,
                        risk_pass=all(bound is not None and bound <= .05 for bound in (*other_bounds, harm.upper)),
                        localized_attempts=sum(record["dropped"] is not None for record in repairs),
                        repaired_multi_decision=len(selected),
                        mean_stress_episodes=mean(len(record["stress_returns"]) for record in repairs) if repairs else 0.)
        return cells


def verdict(cells):
    translated = [dict(row, arm=PAIRED_ARMS[ARMS.index(row["arm"])]) if row["qualified"] else row for row in cells]
    basic = paired_verdict(translated)
    stationary = [row for row in cells if row["qualified"] and row["arm"] == ARMS[1]
                  and row["phase"] == "final" and row["regime"] == "stationary"]
    passed = sum(row["false_alarm_upper"] <= .05 for row in stationary)
    return dict(basic, stationary_false_alarm_pass=passed, passed=basic["passed"] and passed == len(stationary))
