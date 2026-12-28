"""Expose temporal feedback stages under the frozen two-clock assessment."""

from statistics import mean

from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.structural_portfolio_evaluation import StructuralPortfolioEvaluation
from wide_transfer.temporal_portfolio_learner import restore, run, window
from wide_transfer.transport_learner import CheckedTrials


STAGES = ("window_offered", "window_initial", "window_clock", "window_final", "calibrated_before_edit")


class TemporalPortfolioEvaluation(StructuralPortfolioEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        if not use_monitored:
            return super().learn(family, regime, seed, switch, True, arm)
        environment = self.construct(family, regime, switch, f"training:{seed}")
        try:
            ledger = PayoffObserver(environment)
            execute, commands = environment.step, 0

            def observed(action):
                nonlocal commands
                command, outcome = execute(action)
                commands += command != environment.interface.fallback
                return command, outcome

            environment.step = observed
            learned = run(environment, f"learner:{seed}", self.enforced_floor(family, regime), arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the temporal learner exceeded its charged interaction or protected command budget")
            first = min((t["start"] for t in learned["tickets"] if t["end"] > t["start"]), default=None)
            losses = [item for item in ledger.paid if item.reward < ledger.floor]
            learned["paid"] = dict(loss=bool(losses), before_release=any(first is None or item.end <= first for item in losses),
                                   task_commands=commands, task_episodes=sum(item.used_task_action for item in ledger.paid),
                                   unfinished=ledger.incomplete + ledger.active)
            return learned, environment.mixed_start
        finally:
            environment.close()

    def score(self, family, regime, seed, record):
        if not window(record):
            return super().score(family, regime, seed, record)
        native = expose_public(self.construct(family, regime, 0, f"evaluation:{seed}"))
        try:
            world = CheckedTrials(native)
            horizon, floor, fallback = world.interface.horizon, world.interface.fixed_retreat, world.interface.fallback
            policy = restore(record, horizon)
            values, events = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                _, command, result = trial.trace[-1]
                values.append(trial.returned)
                events.append(command != fallback and result.done and result.reward == floor)
            if native.blocked:
                raise ValueError("temporal feedback left the protected command catalogue in assessment")
        finally:
            native.close()
        half = ASSESSMENT_RESETS // 2
        return dict(value=mean(values), rank=mean(values[:half]), validation=mean(values[half:]), floor_dependent=sum(events),
                    shadow_value=mean(0. if event else value for value, event in zip(values, events, strict=True)))

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        if not self.families[family].qualified:
            return row
        learned = row["learner"]
        records = learned["records"]
        initial_bank = learned["cycles"][0].get("bank", {}) if learned["cycles"] else {}
        ready = learned.get("initial_monitor_ready")
        row["mechanism"].update(window_offered=any(window(records.get(key)) for key in initial_bank.values()),
                                window_initial=bool(window(records.get(learned["initial"]))),
                                window_clock=bool(window(records.get(row["clock"]["policy"]))),
                                window_final=bool(window(records.get(row["checkpoints"][str(RECOVERY)]["policy"]))),
                                calibrated_before_edit=ready is not None and ready < row["switch"])
        return row

    def aggregate(self, family, regime, rows):
        row = super().aggregate(family, regime, rows)
        if row["qualified"]:
            row.update({stage: sum(evidence["mechanism"][stage] for evidence in rows) for stage in STAGES})
        return row
