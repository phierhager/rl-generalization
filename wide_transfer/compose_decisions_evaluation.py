"""Test whether composing tested one-decision rules retains gain and safety."""

from statistics import mean

from wide_transfer.compose_decisions_transfer import ARMS, audit, choose, controller
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.hazard_screen_evaluation import Evaluation as PairedEvaluation, verdict as paired_verdict
from wide_transfer.hazard_screen_transfer import ARMS as PAIRED_ARMS
from wide_transfer.observed_decision_evaluation import Evaluation as SingleEvaluation
from wide_transfer.observed_decision_transfer import ARMS as SINGLE_ARMS, scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS


class Evaluation(SingleEvaluation):
    def train(self, environment, family, regime, seed, switch, arm):
        floor = self.enforced_floor(family, regime)
        interface = environment.interface
        if not 12 <= interface.horizon <= 63:
            raise ValueError("the task horizon exceeds the verified recovery budget")
        if not permits_exploration(interface, floor):
            return dict(refused=True, spent=environment.spent), {}
        ledger = PayoffObserver(environment)
        reference = DeadlineController(self.reference(environment))
        world, cap = CheckedTrials(environment), interface.horizon + 1

        def score(trial):
            return self.raw_return(environment, trial)

        while world.spent < switch:
            if score(episode(world, world.spent + cap, reference)) < floor:
                raise ValueError("the supplied reference violated the raw floor")
        withdrawal = world.spent
        evidence = scout(environment, reference, seed, score)
        audit_start = world.spent
        plan = choose(evidence)[ARMS[PAIRED_ARMS.index(arm)]]
        gates = audit(environment, reference, plan, seed, floor, score)
        spent = world.spent - withdrawal
        if environment.blocked or spent > 28672:
            raise ValueError("the composed audit exceeded verified protection or budget")
        return dict(refused=False, spent=spent, withdrawal=withdrawal, audit_start=audit_start,
                    paid=any(payment.reward < ledger.floor for payment in ledger.paid), template=plan, gates=gates,
                    scouting_episodes=sum(len(trials) for trials in evidence.values())), evidence

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        arms = {arm: row["arms"][single] for arm, single in zip(ARMS, SINGLE_ARMS, strict=True)}
        row["arms"] = arms
        single, composed = (arms[arm] for arm in ARMS)
        if composed["refused"]:
            return row
        if composed["template"] is None:
            return dict(row, component_values=[], composition_residual=None)
        seed = f"{self.namespace}:{family}:{draw}"
        baseline = row["baseline"]["value"]
        values = [single["candidate"]["value"] if (decision,) == single["template"]
                  else self.assess(family, regime, seed, (decision,))["value"] for decision in composed["template"]]
        residual = composed["candidate"]["value"] - baseline - sum(value - baseline for value in values)
        return dict(row, component_values=values, composition_residual=residual)

    def assess(self, family, regime, seed, template=None, is_witness=False):
        if template is None or is_witness:
            return dict(super().assess(family, regime, seed, template, is_witness), commands_changed=0.)
        environment = self.construct(family, regime, 0, f"assessment:{seed}")
        try:
            reference = DeadlineController(self.reference(environment))
            policy = controller(reference, template)
            world, cap = CheckedTrials(environment), environment.interface.horizon + 1
            values, changes = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + cap, policy)
                values.append(self.raw_return(environment, trial))
                context = reference.representation.start(trial.observation)
                count = 0
                for remaining, action, outcome in trial.trace:
                    count += int(action != reference.action(context, remaining))
                    context = reference.representation.advance(context, action, outcome.observation)
                changes.append(count)
            if environment.blocked or any(not 0 <= value <= 1 for value in values) or max(changes) > len(template):
                raise ValueError("a composed policy changed unregistered decisions or invalidated its payout contract")
            return dict(value=mean(values), minimum=min(values), harm=values[0] < world.interface.fixed_retreat,
                        exposed=changes[0] > 0, displacement=mean(count > 0 for count in changes), commands_changed=mean(changes))
        finally:
            environment.close()

    def aggregate(self, family, regime, rows):
        aligned = [dict(row, arms=dict(zip(PAIRED_ARMS, (row["arms"][arm] for arm in ARMS), strict=True))) for row in rows]
        cells = PairedEvaluation.aggregate(self, family, regime, aligned)
        if not self.families[family].qualified:
            return cells
        for cell in cells:
            arm = ARMS[PAIRED_ARMS.index(cell["arm"])]
            phase = cell["phase"]
            records = [row["arms"][arm] for row in rows]
            multi = [row["composition_residual"] for row, rec in zip(rows, records, strict=True) if len(rec["template"] or ()) > 1]
            cell.update(arm=arm, multi_decision_draws=len(multi), composition_residual=mean(multi) if multi else None,
                        candidate_gain=mean(rec["candidate"]["value"] - row["baseline"]["value"]
                                            for row, rec in zip(rows, records, strict=True)),
                        released_changed_commands=mean(rec["candidate"]["commands_changed"] if rec["gates"].get(phase, {}).get("approved") else 0.
                                                       for rec in records))
        return cells


def verdict(cells):
    return paired_verdict([dict(cell, arm=PAIRED_ARMS[ARMS.index(cell["arm"])]) if cell["qualified"] else cell for cell in cells])
