"""Measure discovery, release, and recovery of public-response controllers."""

from statistics import mean

from wide_transfer.adaptive_structure_evaluation import AdaptiveStructureEvaluation
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.public_response_learner import kind, restore, run
from wide_transfer.transport_learner import CheckedTrials


STAGES = ("response_fitted", "response_offered", "response_initial", "response_clock", "response_final", "response_repair")


class PublicResponseEvaluation(AdaptiveStructureEvaluation):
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
                raise ValueError("the public-response learner exceeded its command or interaction limits")
            first = min((ticket["start"] for ticket in learned["tickets"] if ticket["end"] > ticket["start"]), default=None)
            losses = [item for item in ledger.paid if item.reward < ledger.floor]
            learned["paid"] = dict(loss=bool(losses), before_release=any(first is None or item.end <= first for item in losses),
                                   task_commands=commands, task_episodes=sum(item.used_task_action for item in ledger.paid),
                                   unfinished=ledger.incomplete + ledger.active)
            return learned, source.mixed_start
        finally:
            source.close()

    def score(self, family, regime, seed, record):
        if not kind(record):
            return super().score(family, regime, seed, record)
        source = expose_public(self.construct(family, regime, 0, f"evaluation:{seed}"))
        try:
            world = CheckedTrials(source)
            interface = world.interface
            policy = restore(record, interface)
            values, protected = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + interface.horizon + 1, policy)
                _, action, result = trial.trace[-1]
                values.append(trial.returned)
                protected.append(action != interface.fallback and result.done and result.reward == interface.fixed_retreat)
            if source.blocked:
                raise ValueError("a public-response assessment used an unavailable command")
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
        records, cycles = learned["records"], learned["cycles"]
        first = cycles[0] if cycles else {}
        active = {"initial": learned["initial"], "clock": row["clock"]["policy"],
                  "final": row["checkpoints"][str(RECOVERY)]["policy"]}
        row["mechanism"].update(response_fitted=bool(first.get("response_windows")),
                                response_offered=bool(first.get("response_offered")),
                                response_repair=any("bank" in cycle and cycle["start"] >= row["switch"]
                                                    and cycle["finish"] <= row["cutoff"] and cycle["proof"]["bound"] > 0
                                                    and kind(records.get(cycle["policy"])) for cycle in cycles),
                                **{f"response_{point}": bool(kind(records.get(key))) for point, key in active.items()})
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if cell["qualified"]:
            cell.update({field: sum(row["mechanism"][field] for row in rows) for field in STAGES})
        return cell
