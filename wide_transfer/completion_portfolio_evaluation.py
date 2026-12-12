"""Measure which completion stages survive at the two registered clocks."""

from statistics import mean

from wide_transfer.completion_portfolio_learner import completion, restore, run
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS
from wide_transfer.motion_portfolio_evaluation import MotionPortfolioEvaluation
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials


STAGES = ("completion_offered", "completion_initial", "completion_clock", "completion_final",
          "completion_repair_attempted", "completion_repair_certified")


class CompletionPortfolioEvaluation(MotionPortfolioEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        if not use_monitored:
            return super().learn(family, regime, seed, switch, True, arm)
        environment = self.construct(family, regime, switch, f"training:{seed}")
        try:
            ledger = PayoffObserver(environment)
            execute, commands = environment.step, 0

            def counted(action):
                nonlocal commands
                executed, outcome = execute(action)
                commands += executed != environment.interface.fallback
                return executed, outcome

            environment.step = counted
            learned = run(environment, f"learner:{seed}", self.enforced_floor(family, regime), arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the completion portfolio left the protected command or interaction limits")
            release = min((item["start"] for item in learned["tickets"] if item["end"] > item["start"]), default=None)
            losses = [item for item in ledger.paid if item.reward < ledger.floor]
            learned["paid"] = dict(loss=bool(losses), before_release=any(release is None or item.end <= release for item in losses),
                                   task_commands=commands, task_episodes=sum(item.used_task_action for item in ledger.paid),
                                   unfinished=ledger.incomplete + ledger.active)
            return learned, environment.mixed_start
        finally:
            environment.close()

    def score(self, family, regime, seed, record):
        if not completion(record):
            return super().score(family, regime, seed, record)
        native = expose_public(self.construct(family, regime, 0, f"evaluation:{seed}"))
        try:
            world = CheckedTrials(native)
            horizon, floor, fallback = world.interface.horizon, world.interface.fixed_retreat, world.interface.fallback
            policy = restore(record, world.interface)
            values, guarded = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                _, command, outcome = trial.trace[-1]
                values.append(trial.returned)
                guarded.append(command != fallback and outcome.done and outcome.reward == floor)
            if native.blocked:
                raise ValueError("the completion assessment left the command catalogue")
        finally:
            native.close()
        middle = ASSESSMENT_RESETS // 2
        return dict(value=mean(values), rank=mean(values[:middle]), validation=mean(values[middle:]), floor_dependent=sum(guarded),
                    shadow_value=mean(0. if depended else value for depended, value in zip(guarded, values, strict=True)))

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        if not self.families[family].qualified:
            return row
        learned = row["learner"]
        records = learned["records"]
        bank = learned["cycles"][0].get("bank", {}) if learned["cycles"] else {}
        repairs = [entry for entry in learned.get("completion_repair", ())
                   if row["switch"] <= entry["start"] <= row["cutoff"]]
        row["mechanism"].update(
            completion_offered=any(completion(records.get(key)) for key in bank.values()),
            completion_initial=completion(records.get(learned["initial"])),
            completion_clock=completion(records.get(row["clock"]["policy"])),
            completion_final=completion(records.get(row["checkpoints"][str(RECOVERY)]["policy"])),
            completion_repair_attempted=bool(repairs),
            completion_repair_certified=any(entry["certified"] and entry["finish"] <= row["cutoff"] for entry in repairs),
        )
        return row

    def aggregate(self, family, regime, rows):
        row = super().aggregate(family, regime, rows)
        if row["qualified"]:
            row.update({stage: sum(item["mechanism"][stage] for item in rows) for stage in STAGES})
        return row
