"""Evaluate weak comparative reversals, recovery, and current-reference gain."""

from statistics import mean

from wide_transfer.bank_repair_evaluation import Evaluation as BankEvaluation, verdict as bank_verdict
from wide_transfer.bank_repair_transfer import ARMS as BANK_ARMS
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.relative_monitor_evaluation import REVERSAL_MARGIN
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.stream_bank_transfer import ARMS, run
from wide_transfer.triggered_audit_transfer import PHASES


OUTER_DRAWS = 768
WEAK_LIMIT = .09
EARLY = 16384
DETECTION_ADVANTAGE = .10


def weak_reversal(row):
    current = row["incumbent_current"]
    return bool(row["nonfalling_reversal"] and row["baseline"]["value"] - current <= WEAK_LIMIT)


class Evaluation(BankEvaluation):
    def case(self, family, regime, draw):
        seed = f"{self.namespace}:{family}:{draw}"
        switch, clocks = schedule(seed)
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
        translated = [dict(row, arms=dict(zip(BANK_ARMS, (row["arms"][arm] for arm in ARMS), strict=True))) for row in rows]
        cells = super().aggregate(family, regime, translated)
        if not self.families[family].qualified:
            return cells
        weak = [weak_reversal(row) for row in rows]
        found = {arm: [eligible and regime != "stationary" and any(
            event["cause"] == "relative" and row["switch"] <= event["time"] <= row["switch"] + EARLY
            for event in row["arms"][arm]["alarms"]) for eligible, row in zip(weak, rows, strict=True)] for arm in ARMS}
        differences = [int(b) - int(a) for a, b in zip(*found.values(), strict=True)]
        tail = .005 / self.qualifying
        for cell in cells:
            arm = ARMS[BANK_ARMS.index(cell["arm"])]
            cell.update(arm=arm, weak_reversals=sum(weak), prompt_weak_alarms=sum(found[arm]),
                        weak_alarm_advantage=mean(differences) if arm == ARMS[1] else None,
                        weak_alarm_lower=paired_lower(differences, tail) if arm == ARMS[1] else None)
        return cells


def verdict(cells):
    translated = [dict(row, arm=BANK_ARMS[ARMS.index(row["arm"])]) if row["qualified"] else row for row in cells]
    basis = bank_verdict(translated)
    families = {row["family"] for row in cells if row["qualified"] and row["arm"] == ARMS[1]
                and row["phase"] == "final" and row["weak_alarm_lower"] >= DETECTION_ADVANTAGE}
    component = basis["component_pass"] and len(families) >= 2
    return dict(basis, weak_detection_advantage_families=len(families), component_pass=component,
                passed=component and basis["joint_80"] == basis["conditions"])
