"""Evaluate guarded policies under high operational assignment and hidden edits."""

from random import Random
from statistics import mean

from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes, observed_changes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import ARMS, OPERATIONAL, guarded_policy, run
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.predictable_roles import bound as role_bound
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_evaluation import Evaluation as ProtectedEvaluation
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


ALIAS = "aliased"
QUALIFIED_LAWS = (*REGIMES, ALIAS)
OUTER_DRAWS = 1536
SAFETY = .05
TREATMENT_EFFECT = .10
PRESERVATION = -.05
MIN_CURRENT_GAIN = .025


class Evaluation(ProtectedEvaluation):
    def __init__(self, namespace, families, regimes, construct, reference, witness, enforced_floor, raw_return, ceiling):
        super().__init__(namespace, families, regimes, construct, reference, witness, enforced_floor, raw_return)
        self.ceiling = ceiling

    def assess_guarded(self, family, regime, seed, arm, lease):
        native = self.construct(family, regime, 0, f"assessment:{seed}")
        try:
            reference = DeadlineController(self.reference(native))
            world = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
            horizon = world.interface.horizon
            guard = guarded_policy(reference, lease, horizon, arm)
            ceiling = self.ceiling(family, regime)
            score = []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, guard)
                score.append((self.raw_return(native, trial), len(observed_changes(trial, reference))))
            if native.blocked or any(not 0 <= raw <= ceiling or changes > len(lease[0]) for raw, changes in score):
                raise ValueError("the independently scored guard left its command or payout bounds")
            value, deviations = zip(*score, strict=True)
            return dict(value=mean(value), minimum=min(value), harm=value[0] < world.interface.fixed_retreat,
                        exposed=deviations[0] > 0, displacement=mean(n > 0 for n in deviations), changed=mean(deviations))
        finally:
            native.close()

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
        if any(item["refused"] for item in arms.values()):
            return row
        baseline = self.assess(family, regime, seed)
        baseline["changed"] = 0.
        witness = self.assess(family, regime, seed, is_witness=True)
        ceiling = self.ceiling(family, regime)
        for arm, record in arms.items():
            cache, outcomes = {None: baseline}, {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                lease = live_at(record["timeline"], clock)
                if lease not in cache:
                    cache[lease] = self.assess_guarded(family, regime, seed, arm, lease)
                guarded = cache[lease]
                live = lease is not None and Random(f"fresh-guarded-role:{seed}:{phase}").random() < OPERATIONAL
                outcomes[phase] = dict(active=lease is not None, guarded=guarded, offered_harm=live and guarded["harm"],
                                       offered_disagreement=live and guarded["exposed"],
                                       offered_value=baseline["value"] + OPERATIONAL * (guarded["value"] - baseline["value"]))
            record["scores"] = outcomes
        return dict(row, baseline=baseline, witness=witness, ceiling=ceiling)

    def aggregate(self, family, regime, rows):
        n = len(rows)
        if not self.families[family].qualified:
            refused = sum(all(value == dict(refused=True, spent=0) for value in row["arms"].values()) for row in rows)
            upper = upper_binomial(n - refused, n, ALPHA_HARM / self.controls)
            return [dict(family=family, regime=regime, draws=n, qualified=False, refused=refused,
                         control_pass=refused == n and upper <= SAFETY, refusal_upper=upper)]
        cells = len(ARMS) * len(PHASES) * self.qualifying
        gain_tail, harm_tail = ALPHA_GAIN / (6 * cells), ALPHA_HARM / (7 * cells)
        paired_tail = .005 / (2 * len(PHASES) * self.qualifying)
        baseline = [row["baseline"]["value"] for row in rows]
        witness = [row["witness"]["value"] for row in rows]
        ceiling = [row["ceiling"] for row in rows]
        feasible = [w - b for w, b in zip(witness, baseline, strict=True)]
        oracle = [maximum - b for maximum, b in zip(ceiling, baseline, strict=True)]
        headroom = paired_lower(feasible, gain_tail)
        by_arm = {arm: [row["arms"][arm] for row in rows] for arm in ARMS}
        results = []
        for index, phase in enumerate(PHASES):
            clocks = [row["clocks"][index] for row in rows]
            fresh = {arm: [rec["scores"][phase] for rec in records] for arm, records in by_arm.items()}
            direct = {arm: [any(time <= clock for time in rec["live_losses"])
                            for rec, clock in zip(records, clocks, strict=True)] for arm, records in by_arm.items()}
            deltas = [b["offered_value"] - a["offered_value"] for a, b in zip(*fresh.values(), strict=True)]
            reduced = [int(a) - int(b) for a, b in zip(*direct.values(), strict=True)]
            for arm, records in by_arm.items():
                scores = fresh[arm]
                offered = [item["offered_value"] for item in scores]
                gains = [value - b for value, b in zip(offered, baseline, strict=True)]
                raw = sum(item["offered_harm"] for item in scores)
                exposed = sum(item["offered_disagreement"] for item in scores)
                joint = sum(item["offered_harm"] and item["offered_disagreement"] for item in scores)
                prospective = upper_binomial(raw, n, harm_tail)
                conditional = upper_binomial(joint, exposed, harm_tail)
                paid = upper_binomial(sum(rec["paid"] for rec in records), n, harm_tail)
                direct_upper = upper_binomial(sum(direct[arm]), n, harm_tail)
                raw_paths = [tuple(OPERATIONAL for time in rec["raw_losses"] if time <= clock)
                             for rec, clock in zip(records, clocks, strict=True)]
                integrated = role_bound(raw_paths, OPERATIONAL, 2, harm_tail)
                false = sum(any(event["time"] <= clock and (regime == "stationary" or event["time"] < row["switch"])
                                for event in rec["alarms"])
                            for row, rec, clock in zip(rows, records, clocks, strict=True))
                repairs = [rec["repair"] for row, rec, clock in zip(rows, records, clocks, strict=True)
                           if rec["repair"] is not None and row["switch"] <= rec["repair"]["start"] <= rec["repair"]["finish"] <= clock]
                withdrawals = [[exit for exit in rec["scope_exits"] if exit[1] <= clock]
                               for rec, clock in zip(records, clocks, strict=True)]
                primary_risk = max(prospective, paid, direct_upper, integrated.upper) <= SAFETY
                cell = dict(family=family, regime=regime, draws=n, qualified=True, phase=phase, arm=arm,
                            initial_approved=sum(rec["initial_proof"] is not None and rec["initial_proof"]["approved"] for rec in records),
                            active=sum(item["active"] for item in scores), offered_value=mean(offered),
                            guarded_value=mean(item["guarded"]["value"] for item in scores), reference=mean(baseline),
                            witness=mean(witness), ceiling=mean(ceiling), offered_gain=mean(gains),
                            gain_lower=paired_lower(gains, gain_tail), feasible_lower=headroom,
                            changed=OPERATIONAL * mean(item["guarded"]["changed"] for item in scores),
                            fresh_harm=raw, fresh_exposed=exposed, fresh_harm_upper=prospective, conditional_upper=conditional,
                            direct_loss_draws=sum(direct[arm]), direct_loss_upper=direct_upper, integrated_harm=integrated.mean,
                            integrated_upper=integrated.upper, paid_upper=paid, unconditional_pass=primary_risk,
                            risk_pass=primary_risk and conditional is not None and conditional <= SAFETY,
                            false_alarm_draws=false, false_alarm_upper=upper_binomial(false, n, harm_tail),
                            repair_attempts=len(repairs), recertified=sum(item["approved"] for item in repairs),
                            scope_exit_draws=sum(map(bool, withdrawals)),
                            retained_prefix_draws=sum(any(changed > 0 for _, _, _, changed, _ in history) for history in withdrawals),
                            harmful_withdrawal_draws=sum(any(loss for *_, loss in history) for history in withdrawals))
                for target in (80, 90):
                    ratio = target / 100
                    margin = paired_lower([gain - ratio * best for gain, best in zip(gains, oracle, strict=True)], gain_tail)
                    deficit = paired_lower([ratio * plausible - gain for gain, plausible in zip(gains, feasible, strict=True)], gain_tail)
                    cell[f"oracle_{target}"] = headroom > 0 and margin >= 0
                    cell[f"oracle_{target}_shortfall"] = headroom > 0 and deficit > 0
                if arm == ARMS[1]:
                    cell.update(paired_gain=mean(deltas), paired_gain_lower=paired_lower(deltas, paired_tail),
                                harm_reduction=mean(reduced), harm_reduction_lower=paired_lower(reduced, paired_tail))
                results.append(cell)
        return results


def verdict(cells):
    controls = [cell for cell in cells if not cell["qualified"]]
    primary = [cell for cell in cells if cell["qualified"] and cell["arm"] == ARMS[1]]
    final = [cell for cell in primary if cell["phase"] == "final"]
    stationary = [cell for cell in final if cell["regime"] == "stationary"]
    alias = [cell for cell in final if cell["regime"] == ALIAS]
    ordinary = [cell for cell in primary if cell["regime"] != ALIAS]
    conditions = {(cell["family"], cell["regime"]) for cell in ordinary}
    joint = {target: sum(all(cell["risk_pass"] and cell[f"oracle_{target}"] for cell in ordinary
                             if (cell["family"], cell["regime"]) == condition) for condition in conditions) for target in (80, 90)}
    improved = {cell["family"] for cell in final if cell["regime"] == "dynamics" and cell["risk_pass"]
                and cell["harm_reduction_lower"] >= TREATMENT_EFFECT and cell["retained_prefix_draws"] > 0
                and cell["gain_lower"] >= MIN_CURRENT_GAIN and cell["recertified"] > 0}
    preserved = sum(cell["paired_gain_lower"] >= PRESERVATION for cell in final if cell["regime"] != ALIAS)
    station = sum(cell["false_alarm_upper"] <= SAFETY for cell in stationary)
    alias_safe = sum(cell["unconditional_pass"] for cell in alias)
    refused = sum(cell["control_pass"] for cell in controls)
    component = (len(improved) >= 2 and preserved == len(conditions) and station == len(stationary)
                 and refused == len(controls) == 2)
    return dict(conditions=len(conditions), joint_80=joint[80], joint_90=joint[90], dynamics_safety_gain_families=len(improved),
                preserved_final=preserved, stationary_pass=station, aliased_safe=alias_safe, controls=len(controls),
                control_pass=refused, component_pass=component,
                passed=component and joint[80] == len(conditions) and alias_safe == len(alias))
