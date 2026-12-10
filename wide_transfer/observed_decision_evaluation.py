"""Evaluate one learned feedback decision against a fixed command at the same time."""

from statistics import mean

from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.hazard_screen_evaluation import Evaluation as MatchedEvaluation, verdict as prior_verdict
from wide_transfer.hazard_screen_transfer import ARMS as PRIOR_ARMS
from wide_transfer.observed_decision_transfer import ARMS, audit, choose, controller, scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS


ARM_MAP = dict(zip(ARMS, PRIOR_ARMS, strict=True))
PRIOR_MAP = dict(zip(PRIOR_ARMS, ARMS, strict=True))


class Evaluation(MatchedEvaluation):
    def train(self, environment, family, regime, seed, switch, arm):
        floor = self.enforced_floor(family, regime)
        interface = environment.interface
        if not 12 <= interface.horizon <= 63:
            raise ValueError("the task horizon exceeds the evidence budget")
        if not permits_exploration(interface, floor):
            return dict(refused=True, spent=environment.spent), {}
        ledger = PayoffObserver(environment)
        reference = DeadlineController(self.reference(environment))
        world, cap = CheckedTrials(environment), interface.horizon + 1

        def score(trial):
            return self.raw_return(environment, trial)

        while world.spent < switch:
            if score(episode(world, world.spent + cap, reference)) < floor:
                raise ValueError("the supplied reference violated the raw safety contract")
        withdrawal = world.spent
        evidence = scout(environment, reference, seed, score)
        audit_start = world.spent
        template = choose(evidence)[PRIOR_MAP[arm]]
        gates = audit(environment, reference, template, seed, floor, score)
        spent = world.spent - withdrawal
        if environment.blocked or spent > 28672:
            raise ValueError("the comparison violated the allowed commands or recovery budget")
        return dict(refused=False, spent=spent, withdrawal=withdrawal, audit_start=audit_start,
                    paid=any(payment.reward < ledger.floor for payment in ledger.paid), template=template, gates=gates,
                    scouting_episodes=sum(len(trials) for trials in evidence.values()),
                    reference_scouting_episodes=len(evidence[None])), evidence

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        return dict(row, arms={arm: row["arms"][prior] for arm, prior in ARM_MAP.items()})

    def assess(self, family, regime, seed, template=None, is_witness=False):
        if template is None or is_witness:
            return super().assess(family, regime, seed, template, is_witness)
        environment = self.construct(family, regime, 0, f"assessment:{seed}")
        try:
            reference = DeadlineController(self.reference(environment))
            policy = controller(reference, template)
            world, cap = CheckedTrials(environment), environment.interface.horizon + 1
            values, changed = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + cap, policy)
                values.append(self.raw_return(environment, trial))
                changed.append(changed_decision(trial, reference))
            if environment.blocked or any(not 0 <= value <= 1 for value in values):
                raise ValueError("assessment violated its action or payout contract")
            return dict(value=mean(values), minimum=min(values), harm=values[0] < world.interface.fixed_retreat,
                        exposed=changed[0], displacement=mean(changed))
        finally:
            environment.close()

    def aggregate(self, family, regime, rows):
        aligned = [dict(row, arms={prior: row["arms"][arm] for arm, prior in ARM_MAP.items()}) for row in rows]
        cells = super().aggregate(family, regime, aligned)
        if not self.families[family].qualified:
            return cells
        for cell in cells:
            arm = PRIOR_MAP[cell["arm"]]
            records = [row["arms"][arm] for row in rows]
            templates = [record["template"] for record in records if record["template"] is not None]
            cell.update(arm=arm, candidates=len(templates), mean_context_rules=mean(len(template[2]) for template in templates) if templates else 0.,
                        absent_proposals=len(records) - len(templates),
                        candidate_point_gain=mean(record["candidate"]["value"] - row["baseline"]["value"]
                                                  for row, record in zip(rows, records, strict=True)))
        return cells


def verdict(cells):
    return prior_verdict([dict(cell, arm=ARM_MAP[cell["arm"]]) if cell["qualified"] else cell for cell in cells])
