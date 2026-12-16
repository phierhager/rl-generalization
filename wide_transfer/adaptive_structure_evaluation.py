"""Evaluate checked structural proposals with the existing recovery protocol."""

from statistics import mean

from wide_transfer.adaptive_structure_learner import RESTORE, restore, run, structure_kind
from wide_transfer.completion_portfolio_evaluation import CompletionPortfolioEvaluation
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials


STAGES = tuple(f"{name}_{stage}" for name in RESTORE for stage in ("offered", "initial", "clock", "final"))


class AdaptiveStructureEvaluation(CompletionPortfolioEvaluation):
    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        if not use_monitored:
            return super().learn(family, regime, seed, switch, False, arm)
        source = self.construct(family, regime, switch, f"training:{seed}")
        try:
            ledger = PayoffObserver(source)
            execute, commands = source.step, 0

            def counted(action):
                nonlocal commands
                executed, outcome = execute(action)
                commands += executed != source.interface.fallback
                return executed, outcome

            source.step = counted
            learned = run(source, f"learner:{seed}", self.enforced_floor(family, regime), arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the structural controller left its protected command or interaction limits")
            first = min((ticket["start"] for ticket in learned["tickets"] if ticket["end"] > ticket["start"]), default=None)
            losses = [item for item in ledger.paid if item.reward < ledger.floor]
            learned["paid"] = dict(loss=bool(losses), before_release=any(first is None or item.end <= first for item in losses),
                                   task_commands=commands, task_episodes=sum(item.used_task_action for item in ledger.paid),
                                   unfinished=ledger.incomplete + ledger.active)
            return learned, source.mixed_start
        finally:
            source.close()

    def score(self, family, regime, seed, record):
        if structure_kind(record) is None:
            return super().score(family, regime, seed, record)
        source = expose_public(self.construct(family, regime, 0, f"evaluation:{seed}"))
        try:
            world = CheckedTrials(source)
            interface = world.interface
            cap = interface.horizon + 1
            controller = restore(record, interface)
            values, protected = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + cap, controller)
                _, action, result = trial.trace[-1]
                values.append(trial.returned)
                protected.append(action != interface.fallback and result.done and result.reward == interface.fixed_retreat)
            if source.blocked:
                raise ValueError("the structural assessment used an unavailable command")
        finally:
            source.close()
        middle = ASSESSMENT_RESETS // 2
        return dict(value=mean(values), rank=mean(values[:middle]), validation=mean(values[middle:]),
                    floor_dependent=sum(protected), shadow_value=mean(0. if p else v for p, v in zip(protected, values, strict=True)))

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        if not self.families[family].qualified:
            return row
        learned = row["learner"]
        records = learned["records"]
        bank = learned["cycles"][0].get("bank", {}) if learned["cycles"] else {}
        offered = {structure_kind(records.get(key)) for key in bank.values()}
        active = {"initial": learned["initial"], "clock": row["clock"]["policy"],
                  "final": row["checkpoints"][str(RECOVERY)]["policy"]}
        for name in RESTORE:
            row["mechanism"][f"{name}_offered"] = name in offered
            for point, key in active.items():
                row["mechanism"][f"{name}_{point}"] = structure_kind(records.get(key)) == name
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if cell["qualified"]:
            cell.update({stage: sum(row["mechanism"][stage] for row in rows) for stage in STAGES})
        return cell
