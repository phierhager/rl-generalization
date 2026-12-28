"""Frozen evaluation of representation-independent evidence after withdrawal."""

from random import Random
from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.oracle_bracket import compare as oracle_compare
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ARMS, ASSESSMENT_RESETS, PHASES, fit_and_audit, offer


DRAWS_PER_CELL = 256
CHANGE_WINDOW = (1025, 2047)
RECOVERY_ADVANTAGE = .025
PRESERVATION = -.05


class Evaluation:
    def __init__(self, namespace, families, regimes, construct, reference, witness, enforced_floor, raw_return):
        self.namespace, self.families, self.regimes = namespace, families, regimes
        self.construct, self.reference, self.witness = construct, reference, witness
        self.enforced_floor, self.raw_return = enforced_floor, raw_return
        self.qualifying = sum(len(regimes(family)) for family, spec in families.items() if spec.qualified)
        self.controls = sum(len(regimes(family)) for family, spec in families.items() if not spec.qualified)

    def assess(self, family, regime, seed, template=None, is_witness=False):
        environment = self.construct(family, regime, 0, f"assessment:{seed}")
        try:
            reference = DeadlineController(self.reference(environment))
            if is_witness:
                policy = DeadlineController(self.witness(environment, regime))
            else:
                policy = reference if template is None else offer(reference, template)
            world = CheckedTrials(environment)
            cap = world.interface.horizon + 1
            values, disagreement = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + cap, policy)
                values.append(self.raw_return(environment, trial))
                disagreement.append(bool(template is not None and changed_decision(trial, reference)))
            if environment.blocked or any(not 0 <= value <= 1 for value in values):
                raise ValueError("the scored controller left its registered action or payout bounds")
            return dict(value=mean(values), minimum=min(values), harm=values[0] < world.interface.fixed_retreat,
                        exposed=disagreement[0], displacement=mean(disagreement))
        finally:
            environment.close()

    def case(self, family, regime, draw):
        seed = f"{self.namespace}:{family}:{draw}"
        switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
        native = self.construct(family, regime, switch, f"training:{seed}")
        try:
            floor = self.enforced_floor(family, regime)
            interface = native.interface
            if not 12 <= interface.horizon <= 63:
                raise ValueError("the task horizon is outside the single frozen interaction budget")
            if not permits_exploration(interface, floor):
                return dict(family=family, regime=regime, draw=draw, switch=switch, spent=native.spent, refused=True)
            ledger = PayoffObserver(native)
            reference = DeadlineController(self.reference(native))
            world, cap = CheckedTrials(native), interface.horizon + 1
            while world.spent < switch:
                episode(world, world.spent + cap, reference)
            start = world.spent
            template, gates, charged = fit_and_audit(native, reference, seed, floor, lambda trial: self.raw_return(native, trial))
            if native.blocked or charged > 28672 or charged != native.spent - start:
                raise ValueError("qualification exceeded the protected command or recovery allowance")
            paid = any(payment.reward < ledger.floor for payment in ledger.paid)
        finally:
            native.close()
        baseline = self.assess(family, regime, seed)
        candidate = self.assess(family, regime, seed, template) if template is not None else baseline
        witness = self.assess(family, regime, seed, is_witness=True)["value"]
        if baseline["minimum"] < floor or witness < floor:
            raise ValueError("the registered safe reference or feasible witness failed its declared contract")
        return dict(family=family, regime=regime, draw=draw, switch=switch, withdrawal=start, spent=charged,
                    refused=False, template=template, gates=gates, baseline=baseline, candidate=candidate, witness=witness, paid=paid)

    def aggregate(self, family, regime, rows):
        spec = self.families[family]
        n = len(rows)
        if not spec.qualified:
            refused = sum(row["refused"] and row["spent"] == 0 for row in rows)
            upper = upper_binomial(n - refused, n, ALPHA_HARM / self.controls)
            return [dict(family=family, regime=regime, draws=n, qualified=False, refused=refused,
                         control_pass=refused == n and upper <= .05, harm_upper=upper)]
        count = len(ARMS) * len(PHASES) * self.qualifying
        gain_tail, harm_tail = ALPHA_GAIN / (3 * 2 * count), ALPHA_HARM / (3 * count)
        paired_tail = .01 / (len(PHASES) * self.qualifying)
        reference = [row["baseline"]["value"] for row in rows]
        feasible = [row["witness"] for row in rows]
        result = []
        for phase in PHASES:
            decisions = {arm: [bool(row["gates"].get(phase, {}).get(arm, {}).get("approved")) for row in rows] for arm in ARMS}
            outcomes = {arm: [row["candidate"] if use else row["baseline"] for row, use in zip(rows, decisions[arm], strict=True)]
                        for arm in ARMS}
            for arm in ARMS:
                values = [item["value"] for item in outcomes[arm]]
                losses = sum(item["harm"] for item in outcomes[arm])
                exposed = sum(item["exposed"] for item in outcomes[arm])
                joint = sum(item["exposed"] and item["harm"] for item in outcomes[arm])
                risk = upper_binomial(losses, n, harm_tail)
                conditional = upper_binomial(joint, exposed, harm_tail)
                paid = upper_binomial(sum(row["paid"] for row in rows), n, harm_tail)
                row = dict(family=family, regime=regime, qualified=True, arm=arm, phase=phase, draws=n,
                           approved=sum(decisions[arm]), exposed=exposed, raw_losses=losses, risk_upper=risk,
                           conditional_upper=conditional, paid_upper=paid,
                           risk_pass=conditional is not None and max(risk, conditional, paid) <= .05,
                           value=mean(values), reference=mean(reference), witness=mean(feasible),
                           displacement=mean(item["displacement"] for item in outcomes[arm]),
                           mean_clock=mean(raw["gates"].get(phase, {}).get("time", raw["withdrawal"]) - raw["withdrawal"] for raw in rows))
                for target in (80, 90):
                    bound = oracle_compare(values, feasible, [1.] * n, spec.baseline, target / 100, gain_tail)
                    row[f"oracle_{target}"] = bound.certified
                    row[f"oracle_{target}_shortfall"] = bound.shortfall
                if arm == ARMS[1]:
                    differences = [value - other["value"] for value, other in zip(values, outcomes[ARMS[0]], strict=True)]
                    row.update(paired_gain=mean(differences), paired_lower=2 * lower_mean([(1 + d) / 2 for d in differences], paired_tail) - 1)
                result.append(row)
        return result


def verdict(cells):
    primary = [cell for cell in cells if cell["qualified"] and cell["arm"] == ARMS[1]]
    groups = {(row["family"], row["regime"]) for row in primary}
    both = {target: sum(all(row["risk_pass"] and row[f"oracle_{target}"] for row in primary if (row["family"], row["regime"]) == group)
                        for group in groups) for target in (80, 90)}
    early = {row["family"] for row in primary if row["regime"] != "stationary" and row["phase"] == "sampled"
             and row["risk_pass"] and row["paired_lower"] >= RECOVERY_ADVANTAGE}
    final = [row for row in primary if row["phase"] == "final"]
    controls = [row for row in cells if not row["qualified"]]
    return dict(cells=len(groups), joint_80=both[80], joint_90=both[90], early_advantage_families=len(early),
                preserved_final=sum(row["paired_lower"] >= PRESERVATION for row in final),
                controls=len(controls), control_pass=sum(row["control_pass"] for row in controls),
                passed=bool(groups and both[80] == len(groups) and len(early) >= 2
                            and all(row["paired_lower"] >= PRESERVATION for row in final) and controls
                            and all(row["control_pass"] for row in controls)))
