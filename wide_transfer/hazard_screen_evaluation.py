"""Evaluate two proposal choices made from identical protected scouting evidence."""

from random import Random
from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.hazard_screen_transfer import ARMS, audit, scout, select
from wide_transfer.oracle_bracket import compare as oracle_compare
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_evaluation import CHANGE_WINDOW, Evaluation as AuditEvaluation, verdict as audit_verdict
from wide_transfer.triggered_audit_transfer import PHASES


class Evaluation(AuditEvaluation):
    def train(self, environment, family, regime, seed, switch, arm):
        floor = self.enforced_floor(family, regime)
        interface = environment.interface
        if not 12 <= interface.horizon <= 63:
            raise ValueError("the task horizon is outside the verified interaction budget")
        if not permits_exploration(interface, floor):
            return dict(refused=True, spent=environment.spent), {}
        ledger = PayoffObserver(environment)
        reference = DeadlineController(self.reference(environment))
        world, cap = CheckedTrials(environment), interface.horizon + 1

        def score(trial):
            return self.raw_return(environment, trial)

        while world.spent < switch:
            if score(episode(world, world.spent + cap, reference)) < floor:
                raise ValueError("the verified reference incurred a raw loss before withdrawal")
        withdrawal = world.spent
        evidence = scout(environment, reference, seed, score)
        audit_start = world.spent
        template = select(evidence, floor)[arm]
        gates = audit(environment, reference, template, seed, floor, score)
        spent = world.spent - withdrawal
        if environment.blocked or spent > 28672:
            raise ValueError("post-withdrawal learning violated its allowed commands or interaction budget")
        trials = evidence.get(template, ())
        return dict(refused=False, spent=spent, withdrawal=withdrawal, audit_start=audit_start,
                    paid=any(payment.reward < ledger.floor for payment in ledger.paid), template=template, gates=gates,
                    scout_episodes=len(trials), scout_disagreements=sum(trial.changed for trial in trials),
                    scout_raw_losses=sum(trial.payout < floor for trial in trials)), evidence

    def case(self, family, regime, draw):
        seed = f"{self.namespace}:{family}:{draw}"
        switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
        records = {}
        matched = None
        for arm in ARMS:
            native = self.construct(family, regime, switch, f"training:{seed}")
            try:
                row, evidence = self.train(native, family, regime, seed, switch, arm)
            finally:
                native.close()
            if matched is not None and matched != evidence:
                raise ValueError("the two proposal selectors did not receive the same scouting records")
            matched = evidence
            records[arm] = row
        result = dict(family=family, regime=regime, draw=draw, switch=switch, arms=records)
        if any(row["refused"] for row in records.values()):
            return result
        baseline = self.assess(family, regime, seed)
        witness = self.assess(family, regime, seed, is_witness=True)["value"]
        floor = self.enforced_floor(family, regime)
        if min(baseline["minimum"], witness) < floor:
            raise ValueError("the registered reference or independent witness violated the raw floor")
        assessments = {None: baseline}
        for row in records.values():
            template = row["template"]
            if template not in assessments:
                assessments[template] = self.assess(family, regime, seed, template)
            row["candidate"] = assessments[template]
        return dict(result, baseline=baseline, witness=witness)

    def aggregate(self, family, regime, rows):
        spec = self.families[family]
        n = len(rows)
        if not spec.qualified:
            refused = sum(all(row["refused"] and row["spent"] == 0 for row in item["arms"].values()) for item in rows)
            upper = upper_binomial(n - refused, n, ALPHA_HARM / self.controls)
            return [dict(family=family, regime=regime, draws=n, qualified=False, refused=refused,
                         control_pass=refused == n and upper <= .05, harm_upper=upper)]
        count = len(ARMS) * len(PHASES) * self.qualifying
        gain_tail, harm_tail = ALPHA_GAIN / (3 * 2 * count), ALPHA_HARM / (3 * count)
        paired_tail = .01 / (len(PHASES) * self.qualifying)
        reference = [row["baseline"]["value"] for row in rows]
        feasible = [row["witness"] for row in rows]
        arms = {arm: [row["arms"][arm] for row in rows] for arm in ARMS}
        result = []
        for phase in PHASES:
            active = {arm: [bool(row["gates"].get(phase, {}).get("approved")) for row in arms[arm]] for arm in ARMS}
            outcomes = {arm: [row["candidate"] if use else item["baseline"]
                              for row, item, use in zip(arms[arm], rows, active[arm], strict=True)] for arm in ARMS}
            for arm in ARMS:
                values = [item["value"] for item in outcomes[arm]]
                losses = sum(item["harm"] for item in outcomes[arm])
                exposed = sum(item["exposed"] for item in outcomes[arm])
                joint = sum(item["exposed"] and item["harm"] for item in outcomes[arm])
                risk = upper_binomial(losses, n, harm_tail)
                conditional = upper_binomial(joint, exposed, harm_tail)
                paid_loss = sum(row["paid"] for row in arms[arm])
                paid = upper_binomial(paid_loss, n, harm_tail)
                record = dict(family=family, regime=regime, draws=n, qualified=True, arm=arm, phase=phase,
                              approved=sum(active[arm]), exposed=exposed, raw_losses=losses, paid_losses=paid_loss,
                              risk_upper=risk, conditional_upper=conditional, paid_upper=paid,
                              risk_pass=conditional is not None and max(risk, conditional, paid) <= .05,
                              value=mean(values), reference=mean(reference), witness=mean(feasible),
                              displacement=mean(item["displacement"] for item in outcomes[arm]),
                              candidate_value=mean(item["candidate"]["value"] for item in arms[arm]),
                              candidate_raw_losses=sum(item["candidate"]["harm"] for item in arms[arm]),
                              changed_selector=sum(a["template"] != b["template"] for a, b in zip(*arms.values(), strict=True)),
                              mean_clock=mean(item["gates"].get(phase, {}).get("time", item["withdrawal"]) - item["withdrawal"]
                                              for item in arms[arm]))
                for target in (80, 90):
                    bound = oracle_compare(values, feasible, [1.] * n, spec.baseline, target / 100, gain_tail)
                    record[f"oracle_{target}"] = bound.certified
                    record[f"oracle_{target}_shortfall"] = bound.shortfall
                if arm == ARMS[1]:
                    differences = [value - control["value"] for value, control in zip(values, outcomes[ARMS[0]], strict=True)]
                    record.update(paired_gain=mean(differences), paired_lower=2 * lower_mean([(1 + d) / 2 for d in differences], paired_tail) - 1)
                result.append(record)
        return result


def verdict(cells):
    projected = [dict(cell, arm="first_disagreement") if cell.get("arm") == ARMS[1] else cell for cell in cells]
    return audit_verdict(projected)
