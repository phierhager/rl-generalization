"""Compare composition-only release with stress testing and independent repair audit."""

from statistics import mean

from wide_transfer.compose_decisions_evaluation import Evaluation as CompositionEvaluation
from wide_transfer.compose_decisions_transfer import ARMS as COMPOSITION_ARMS, choose
from wide_transfer.composition_backoff_transfer import ARMS, audit, stress
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.hazard_screen_evaluation import Evaluation as PairedEvaluation, verdict as paired_verdict
from wide_transfer.hazard_screen_transfer import ARMS as PAIRED_ARMS
from wide_transfer.observed_decision_transfer import scout
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.transport_learner import CheckedTrials


class Evaluation(CompositionEvaluation):
    def train(self, environment, family, regime, seed, switch, arm):
        floor = self.enforced_floor(family, regime)
        interface = environment.interface
        if not 12 <= interface.horizon <= 63:
            raise ValueError("the task horizon exceeds the common episode budget")
        if not permits_exploration(interface, floor):
            return dict(refused=True, spent=environment.spent), {}
        ledger = PayoffObserver(environment)
        reference = DeadlineController(self.reference(environment))
        world, cap = CheckedTrials(environment), interface.horizon + 1

        def score(trial):
            return self.raw_return(environment, trial)

        while world.spent < switch:
            if score(episode(world, world.spent + cap, reference)) < floor:
                raise ValueError("the reference violated its independently verified raw contract")
        withdrawal = world.spent
        evidence = scout(environment, reference, seed, score)
        scout_end = world.spent
        alternatives = choose(evidence)
        single, proposed = (alternatives[name] for name in COMPOSITION_ARMS)
        screened = stress(environment, reference, proposed, score) if arm == PAIRED_ARMS[1] else ()
        backoff = bool(screened and screened[-1] < floor)
        selected = single if backoff else proposed
        audit_start = world.spent
        gates = audit(environment, reference, selected, seed, len(screened), floor, score)
        spent = world.spent - withdrawal
        if environment.blocked or spent > 28672:
            raise ValueError("stress testing and audit exceeded their shared recovery allowance")
        return dict(refused=False, spent=spent, withdrawal=withdrawal, scout_end=scout_end, audit_start=audit_start,
                    paid=any(payment.reward < ledger.floor for payment in ledger.paid), template=selected, gates=gates,
                    proposed=proposed, single=single, stress_returns=screened, backoff=backoff), evidence

    def case(self, family, regime, draw):
        row = PairedEvaluation.case(self, family, regime, draw)
        return dict(row, arms={name: row["arms"][paired] for name, paired in zip(ARMS, PAIRED_ARMS, strict=True)})

    def aggregate(self, family, regime, rows):
        aligned = [dict(row, arms=dict(zip(PAIRED_ARMS, (row["arms"][name] for name in ARMS), strict=True))) for row in rows]
        cells = PairedEvaluation.aggregate(self, family, regime, aligned)
        if not self.families[family].qualified:
            return cells
        for cell in cells:
            arm = ARMS[PAIRED_ARMS.index(cell["arm"])]
            phase = cell["phase"]
            records = [row["arms"][arm] for row in rows]
            other = [row["arms"][ARMS[0]]["candidate"]["minimum"] for row in rows]
            cell.update(arm=arm, backoff=sum(item["backoff"] for item in records),
                        backoff_approved=sum(item["backoff"] and item["gates"].get(phase, {}).get("approved", False) for item in records),
                        proposed_risky=sum(payout < self.families[family].baseline for payout in other),
                        risky_backoff=sum(item["backoff"] and payout < self.families[family].baseline
                                          for item, payout in zip(records, other, strict=True)),
                        mean_stress_episodes=mean(len(item["stress_returns"]) for item in records),
                        mean_audit_episodes=mean(item["gates"].get(phase, {}).get("audit_episodes", 0) for item in records))
        return cells


def verdict(cells):
    return paired_verdict([dict(cell, arm=PAIRED_ARMS[ARMS.index(cell["arm"])]) if cell["qualified"] else cell for cell in cells])
