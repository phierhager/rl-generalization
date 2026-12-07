"""Assess shared command values with a common deployment and exploration risk gate."""

from statistics import mean

from wide_transfer.checked_command_loop import run
from wide_transfer.checked_command_online_development import uses_scores
from wide_transfer.checked_command_value import restore
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS, LIFT, assessment as monitored_assessment
from wide_transfer.live_response_learner import ARMS
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.partial_repair_evaluation import PartialRepairEvaluation
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ALPHA_HARM, upper_binomial
from wide_transfer.transport_learner import CheckedTrials


class CheckedCommandEvaluation(PartialRepairEvaluation):
    def __init__(self, namespace, families, construct, regimes, oracle_upper, enforced_floor):
        super().__init__(namespace, families, construct, regimes, oracle_upper)
        self.enforced_floor = enforced_floor

    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        environment = self.construct(family, regime, switch, f"training:{seed}")
        try:
            ledger = PayoffObserver(environment)
            observed_step = environment.step
            task_commands = 0

            def count_commands(command):
                nonlocal task_commands
                executed, outcome = observed_step(command)
                task_commands += executed != environment.interface.fallback
                return executed, outcome

            environment.step = count_commands
            floor = self.enforced_floor(family, regime)
            result = run(environment, f"learner:{seed}", floor, use_monitored, arm)
            if result["spent"] != TOTAL or result["blocked"]:
                raise ValueError("the registered learner left the charged interaction or action budget")
            first = min((ticket["start"] for ticket in result["tickets"] if ticket["end"] > ticket["start"]), default=None)
            losses = [p for p in ledger.paid if p.reward < ledger.floor]
            paid = dict(loss=bool(losses), before_release=any(first is None or p.end <= first for p in losses),
                        task_commands=task_commands, task_episodes=sum(p.used_task_action for p in ledger.paid),
                        unfinished=ledger.incomplete + ledger.active)
            return dict(result, paid=paid), environment.mixed_start
        finally:
            environment.close()

    def score(self, family, regime, seed, record):
        if not uses_scores(record):
            return super().score(family, regime, seed, record)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            if world.interface.features:
                expose_public(world)
            checked = CheckedTrials(world)
            horizon, fallback = world.interface.horizon, world.interface.fallback
            floor = self.families[family].baseline
            policy = restore(record, horizon)
            values, guarded = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(checked, checked.spent + horizon + 1, policy)
                _, action, result = trial.trace[-1]
                values.append(trial.returned)
                guarded.append(action != fallback and result.done and result.reward == floor)
            if world.blocked:
                raise ValueError("the scored availability policy used an invalid command")
        finally:
            world.close()
        middle = ASSESSMENT_RESETS // 2
        return dict(value=mean(values), rank=mean(values[:middle]), validation=mean(values[middle:]),
                    floor_dependent=sum(guarded), shadow_value=mean(0.0 if mark else value for mark, value in zip(guarded, values)))

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        learner = row["learner"]
        row["mechanism"]["paid"] = learner["paid"]
        if self.families[family].qualified:
            checkpoint = "initial" if regime == "stationary" else str(row["cutoff"] - row["switch"])
            key = row["checkpoints"][checkpoint]["policy"]
            records = learner["records"]
            row["mechanism"]["ranking_live"] = uses_scores(records.get(key))
            row["mechanism"]["ranking_offered"] = any(uses_scores(records.get(option)) for c in learner["cycles"]
                                                       for option in c.get("bank", {}).values())
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        n = len(rows)
        flags = [row["mechanism"] for row in rows]
        total = 3 * self.qualified + 2 * self.controls
        tail = ALPHA_HARM / total
        paid = [f["paid"] for f in flags]
        loss = sum(f["loss"] for f in paid)
        harm_upper = upper_binomial(cell["potential_harm"], n, tail)
        paid_upper = upper_binomial(loss, n, tail)
        cell.update(harm_upper=harm_upper, paid_harm_upper=paid_upper, paid_harm=loss,
                    paid_harm_before_release=sum(f["before_release"] for f in paid),
                    task_commands=sum(f["task_commands"] for f in paid), task_episodes=sum(f["task_episodes"] for f in paid),
                    unfinished=sum(f["unfinished"] for f in paid))
        if not cell["qualified"]:
            cell["control_pass"] = cell["control_pass"] and max(harm_upper, paid_upper) <= .05 and cell["task_commands"] == 0
            return cell

        exposed = cell["exposed"]
        conditional = upper_binomial(cell["potential_harm"], exposed, tail) if exposed else None
        cell["conditional_harm_upper"] = conditional
        cell["risk_pass"] = conditional is not None and max(harm_upper, conditional, paid_upper) <= .05
        for field in ("ranking_live", "ranking_offered"):
            cell[field] = sum(f[field] for f in flags)
        cell["ranking_gain_pass"] = cell["ranking_live"] > 0 and cell["previous_lower"] >= LIFT
        return cell


def assessment(cells):
    base = monitored_assessment(cells)
    ranking_families = len({c["family"] for c in cells if c.get("ranking_gain_pass")})
    passed = (base["qualifying"] > 0 and base["joint_pass"] == base["qualifying"]
              and base["preserved"] == base["qualifying"] and base["control_pass"] == base["controls"]
              and ranking_families >= 2)
    return dict(base, ranking_lift_families=ranking_families, passed=passed)
