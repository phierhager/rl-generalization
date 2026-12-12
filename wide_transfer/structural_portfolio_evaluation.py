"""Assess structural proposal and repair stages against the previous sealed learner."""

from statistics import mean

from wide_transfer.assignment_portfolio_development import assignment
from wide_transfer.certified_feedback_switch_evaluation import FeedbackSwitchEvaluation
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.structural_portfolio_learner import restore, run
from wide_transfer.transport_learner import CheckedTrials


STAGES = ("assignment_offered", "assignment_initial", "assignment_clock", "assignment_cutoff",
          "structural_repair_attempted", "early_structural_release")


class StructuralPortfolioEvaluation(FeedbackSwitchEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        if not use_monitored:
            return super().learn(family, regime, seed, switch, True, arm)
        environment = self.construct(family, regime, switch, f"training:{seed}")
        try:
            observer = PayoffObserver(environment)
            step = environment.step
            task_commands = 0

            def monitored(command):
                nonlocal task_commands
                executed, result = step(command)
                task_commands += executed != environment.interface.fallback
                return executed, result

            environment.step = monitored
            learned = run(environment, f"learner:{seed}", self.enforced_floor(family, regime), arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the structural portfolio exceeded its protected command interface or budget")
            release = min((row["start"] for row in learned["tickets"] if row["end"] > row["start"]), default=None)
            losses = [payment for payment in observer.paid if payment.reward < observer.floor]
            learned["paid"] = dict(loss=bool(losses), before_release=any(release is None or p.end <= release for p in losses),
                                   task_commands=task_commands, task_episodes=sum(p.used_task_action for p in observer.paid),
                                   unfinished=observer.incomplete + observer.active)
            return learned, environment.mixed_start
        finally:
            environment.close()

    def score(self, family, regime, seed, record):
        if not assignment(record):
            return super().score(family, regime, seed, record)
        environment = expose_public(self.construct(family, regime, 0, f"evaluation:{seed}"))
        try:
            world = CheckedTrials(environment)
            horizon, fallback = world.interface.horizon, world.interface.fallback
            policy = restore(record, horizon)
            floor = world.interface.fixed_retreat
            values, floor_events = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                _, command, result = trial.trace[-1]
                values.append(trial.returned)
                floor_events.append(command != fallback and result.done and result.reward == floor)
            if environment.blocked:
                raise ValueError("assignment assessment left the protected command interface")
        finally:
            environment.close()
        half = ASSESSMENT_RESETS // 2
        return dict(value=mean(values), rank=mean(values[:half]), validation=mean(values[half:]),
                    floor_dependent=sum(floor_events), shadow_value=mean(0. if event else value for event, value in zip(floor_events, values, strict=True)))

    def case(self, family, regime, draw):
        result = super().case(family, regime, draw)
        if not self.families[family].qualified:
            return result
        learned = result["learner"]
        controls = learned["records"]
        initial_options = learned["cycles"][0].get("bank", {}) if learned["cycles"] else {}
        repairs = [repair for cycle in learned["cycles"] for repair in cycle.get("structural_repair", ())
                   if result["switch"] < repair["start"] <= result["cutoff"]]
        result["mechanism"].update(
            assignment_offered=any(assignment(controls.get(key)) for key in initial_options.values()),
            assignment_initial=assignment(controls.get(learned["initial"])),
            assignment_clock=assignment(controls.get(result["clock"]["policy"])),
            assignment_cutoff=assignment(controls.get(result["checkpoints"][str(RECOVERY)]["policy"])),
            structural_repair_attempted=bool(repairs),
            early_structural_release=any(repair["early_cert"] for repair in repairs),
        )
        return result

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if cell["qualified"]:
            cell.update({key: sum(row["mechanism"][key] for row in rows) for key in STAGES})
        return cell
