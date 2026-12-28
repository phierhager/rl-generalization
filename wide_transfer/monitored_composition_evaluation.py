"""Measure blind detection, operational harm, and independently recertified gain."""

from random import Random
from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.compose_decisions_evaluation import Evaluation as CompositionEvaluation
from wide_transfer.hazard_screen_evaluation import verdict as paired_verdict
from wide_transfer.hazard_screen_transfer import ARMS as PAIRED_ARMS
from wide_transfer.monitored_composition_transfer import ARMS, RECOVERY, SAMPLE_OFFSETS, SWITCH, run
from wide_transfer.oracle_bracket import compare as oracle_compare
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, upper_binomial
from wide_transfer.triggered_audit_transfer import PHASES


EARLY_DELAY = 1024
DETECTION_ADVANTAGE = .10


def live_at(timeline, clock):
    return next(plan for time, plan in reversed(timeline) if time <= clock)


class Evaluation(CompositionEvaluation):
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
        spec = self.families[family]
        n = len(rows)
        if not spec.qualified:
            refused = sum(all(arm["refused"] and arm["spent"] == 0 for arm in row["arms"].values()) for row in rows)
            upper = upper_binomial(n - refused, n, ALPHA_HARM / self.controls)
            return [dict(family=family, regime=regime, draws=n, qualified=False, refused=refused,
                         control_pass=refused == n and upper <= .05, harm_upper=upper)]
        count = len(ARMS) * len(PHASES) * self.qualifying
        gain_tail, harm_tail = ALPHA_GAIN / (3 * 2 * count), ALPHA_HARM / (5 * count)
        paired_tail = .005 / (len(PHASES) * self.qualifying)
        result = []
        feasible = [row["witness"] for row in rows]
        baseline = mean(row["baseline"]["value"] for row in rows)
        for phase, clock_index in zip(PHASES, range(len(PHASES)), strict=True):
            outcomes = {arm: [row["arms"][arm]["scores"][phase] for row in rows] for arm in ARMS}
            limits = [row["clocks"][clock_index] for row in rows]
            detected = {arm: [regime != "stationary" and any(row["switch"] <= event["time"] <= row["switch"] + EARLY_DELAY
                                                           for event in row["arms"][arm]["alarms"]) for row in rows] for arm in ARMS}
            for arm in ARMS:
                policy = outcomes[arm]
                values = [score["value"] for score in policy]
                records = [row["arms"][arm] for row in rows]
                losses = sum(item["harm"] for item in policy)
                exposed = sum(item["exposed"] for item in policy)
                joint = sum(item["harm"] and item["exposed"] for item in policy)
                raw, conditional = upper_binomial(losses, n, harm_tail), upper_binomial(joint, exposed, harm_tail)
                paid = upper_binomial(sum(item["paid"] for item in records), n, harm_tail)
                harm_live = sum(any(time <= limit for time in item["live_losses"])
                                for limit, item in zip(limits, records, strict=True))
                live_upper = upper_binomial(harm_live, n, harm_tail)
                false = sum(any(event["time"] < row["switch"] or regime == "stationary" for event in item["alarms"]
                                if event["time"] <= limit) for row, limit, item in zip(rows, limits, records, strict=True))
                cell = dict(family=family, regime=regime, draws=n, qualified=True, phase=phase, arm=arm,
                            approved=sum(item["active"] for item in policy), exposed=exposed, raw_losses=losses,
                            risk_upper=raw, conditional_upper=conditional, paid_upper=paid,
                            live_harm_draws=harm_live, live_harm_upper=live_upper,
                            risk_pass=conditional is not None and max(raw, conditional, paid, live_upper) <= .05,
                            initial_approved=sum(item["initial"] is not None for item in records), detected_within_1024=sum(detected[arm]),
                            alarms_before_edit_or_stationary=false, false_alarm_upper=upper_binomial(false, n, harm_tail),
                            recovered=sum(item["repair"] is not None and item["repair"]["approved"] and row["switch"] <= item["repair"]["start"]
                                          and item["repair"]["finish"] <= limit for row, limit, item in zip(rows, limits, records, strict=True)),
                            live_episodes=sum(sum(row["switch"] <= time <= limit for time in item["live_times"])
                                              for row, limit, item in zip(rows, limits, records, strict=True)),
                            monitoring_probe_losses=sum(item["protected_losses"] for item in records),
                            complete_monitored_episodes=sum(item["monitored_episodes"] for item in records),
                            operational_episode_fraction=sum(len(item["live_times"]) for item in records)
                            / sum(item["monitored_episodes"] for item in records),
                            protected_candidate_episodes=sum(item["protected_candidate_episodes"] for item in records),
                            value=mean(values), reference=baseline, witness=mean(feasible),
                            displacement=mean(item["displacement"] for item in policy))
                for target in (80, 90):
                    bound = oracle_compare(values, feasible, [1.] * n, spec.baseline, target / 100, gain_tail)
                    cell[f"oracle_{target}"] = bound.certified
                    cell[f"oracle_{target}_shortfall"] = bound.shortfall
                if arm == ARMS[1]:
                    deltas = [value - other["value"] for value, other in zip(values, outcomes[ARMS[0]], strict=True)]
                    detection_deltas = [int(current) - int(earlier) for current, earlier in zip(detected[arm], detected[ARMS[0]], strict=True)]
                    cell.update(paired_gain=mean(deltas), paired_lower=2. * lower_mean([(1. + d) / 2. for d in deltas], paired_tail) - 1.)
                    cell.update(detection_gain=mean(detection_deltas),
                                detection_lower=2. * lower_mean([(1. + d) / 2. for d in detection_deltas], paired_tail) - 1.)
                result.append(cell)
        return result


def verdict(cells):
    aligned = [dict(row, arm=PAIRED_ARMS[ARMS.index(row["arm"])]) if row["qualified"] else row for row in cells]
    basic = paired_verdict(aligned)
    main = [row for row in cells if row["qualified"] and row["arm"] == ARMS[1] and row["phase"] == "final"]
    detects = {row["family"] for row in main if row["regime"] != "stationary" and row["detection_lower"] >= DETECTION_ADVANTAGE}
    stationary = [row for row in main if row["regime"] == "stationary"]
    alarm_pass = sum(row["false_alarm_upper"] <= .05 for row in stationary)
    return dict(basic, detection_advantage_families=len(detects), stationary_false_alarm_pass=alarm_pass,
                passed=basic["passed"] and len(detects) >= 2 and alarm_pass == len(stationary))
