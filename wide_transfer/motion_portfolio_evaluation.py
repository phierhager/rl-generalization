"""Measure checked motion discovery, release, and repair at both recovery clocks."""

from statistics import mean

from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS
from wide_transfer.motion_portfolio_learner import coverage, restore, run
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.temporal_portfolio_evaluation import TemporalPortfolioEvaluation
from wide_transfer.transport_learner import CheckedTrials


STAGES = ("coverage_offered", "coverage_initial", "coverage_clock", "coverage_final",
          "layout_repair_attempted", "layout_repair_certified")


class MotionPortfolioEvaluation(TemporalPortfolioEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        if not use_monitored:
            return super().learn(family, regime, seed, switch, True, arm)
        environment = self.construct(family, regime, switch, f"training:{seed}")
        try:
            ledger = PayoffObserver(environment)
            step, commands = environment.step, 0

            def measured(action):
                nonlocal commands
                executed, outcome = step(action)
                commands += executed != environment.interface.fallback
                return executed, outcome

            environment.step = measured
            learned = run(environment, f"learner:{seed}", self.enforced_floor(family, regime), arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the motion portfolio left the protected command or interaction budget")
            release = min((item["start"] for item in learned["tickets"] if item["end"] > item["start"]), default=None)
            losses = [item for item in ledger.paid if item.reward < ledger.floor]
            learned["paid"] = dict(loss=bool(losses), before_release=any(release is None or item.end <= release for item in losses),
                                   task_commands=commands, task_episodes=sum(item.used_task_action for item in ledger.paid),
                                   unfinished=ledger.incomplete + ledger.active)
            return learned, environment.mixed_start
        finally:
            environment.close()

    def score(self, family, regime, seed, record):
        if not coverage(record):
            return super().score(family, regime, seed, record)
        native = expose_public(self.construct(family, regime, 0, f"evaluation:{seed}"))
        try:
            world = CheckedTrials(native)
            horizon, floor, fallback = world.interface.horizon, world.interface.fixed_retreat, world.interface.fallback
            policy = restore(record, world.interface)
            values, floor_use = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                _, command, result = trial.trace[-1]
                values.append(trial.returned)
                floor_use.append(command != fallback and result.done and result.reward == floor)
            if native.blocked:
                raise ValueError("coverage assessment left the protected command catalogue")
        finally:
            native.close()
        half = ASSESSMENT_RESETS // 2
        return dict(value=mean(values), rank=mean(values[:half]), validation=mean(values[half:]), floor_dependent=sum(floor_use),
                    shadow_value=mean(0. if used else value for used, value in zip(floor_use, values, strict=True)))

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        if not self.families[family].qualified:
            return row
        learned = row["learner"]
        stored = learned["records"]
        bank = learned["cycles"][0].get("bank", {}) if learned["cycles"] else {}
        retained = [item for item in learned.get("layout_repair", ()) if row["switch"] <= item["start"] <= row["cutoff"]]
        row["mechanism"].update(
            coverage_offered=any(coverage(stored.get(record)) for record in bank.values()),
            coverage_initial=coverage(stored.get(learned["initial"])),
            coverage_clock=coverage(stored.get(row["clock"]["policy"])),
            coverage_final=coverage(stored.get(row["checkpoints"][str(RECOVERY)]["policy"])),
            layout_repair_attempted=bool(retained),
            layout_repair_certified=any(item["certified"] and item["finish"] <= row["cutoff"] for item in retained),
        )
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if cell["qualified"]:
            cell.update({name: sum(bool(row["mechanism"][name]) for row in rows) for name in STAGES})
        return cell
