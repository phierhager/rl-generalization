"""Grade the relative feedback learner with matched oracle and recovery evidence."""

from math import isfinite
from random import Random
from statistics import mean

from wide_transfer.certified_feedback_switch_loop import run
from wide_transfer.checked_command_evaluation import CheckedCommandEvaluation
from wide_transfer.continual_evaluation import EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.equilibrium_feedback_loop import restore, uses_equilibrium
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS
from wide_transfer.oracle_bracket import compare as oracle_compare
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ALPHA_GAIN, ticket_at
from wide_transfer.transport_learner import CheckedTrials


class FeedbackSwitchEvaluation(CheckedCommandEvaluation):
    def __init__(self, namespace, families, construct, regimes, oracle_bracket, enforced_floor):
        super().__init__(namespace, families, construct, regimes, lambda _family, _regime, _draw: 1.0, enforced_floor)
        self.oracle_bracket = oracle_bracket

    def learn(self, family, regime, seed, switch, use_monitored, arm=ARMS[1]):
        if not use_monitored:
            return super().learn(family, regime, seed, switch, True, arm)
        environment = self.construct(family, regime, switch, f"training:{seed}")
        try:
            ledger = PayoffObserver(environment)
            step = environment.step
            commands = 0

            def observed(command):
                nonlocal commands
                executed, outcome = step(command)
                commands += executed != environment.interface.fallback
                return executed, outcome

            environment.step = observed
            learned = run(environment, f"learner:{seed}", self.enforced_floor(family, regime), arm)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("the relative feedback learner violated the frozen budget or command interface")
            first = min((t["start"] for t in learned["tickets"] if t["end"] > t["start"]), default=None)
            losses = [payment for payment in ledger.paid if payment.reward < ledger.floor]
            learned["paid"] = dict(loss=bool(losses), before_release=any(first is None or p.end <= first for p in losses),
                                   task_commands=commands, task_episodes=sum(p.used_task_action for p in ledger.paid),
                                   unfinished=ledger.incomplete + ledger.active)
            return learned, environment.mixed_start
        finally:
            environment.close()

    def score(self, family, regime, seed, record):
        if not uses_equilibrium(record):
            return super().score(family, regime, seed, record)
        environment = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            expose_public(environment)
            world = CheckedTrials(environment)
            horizon, fallback = world.interface.horizon, world.interface.fallback
            floor = self.families[family].baseline
            policy = restore(record, horizon)
            values, guarded = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + horizon + 1, policy)
                _, command, outcome = trial.trace[-1]
                values.append(trial.returned)
                guarded.append(command != fallback and outcome.done and outcome.reward == floor)
            if environment.blocked:
                raise ValueError("the independent feedback assessment used an invalid command")
        finally:
            environment.close()
        middle = ASSESSMENT_RESETS // 2
        return dict(value=mean(values), rank=mean(values[:middle]), validation=mean(values[middle:]),
                    floor_dependent=sum(guarded), shadow_value=mean(0.0 if mark else value for mark, value in zip(guarded, values)))

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        if not self.families[family].qualified:
            return row
        seed = f"{self.namespace}:{family}:{draw}"
        clock = row["switch"] + Random(f"independent-recovery-clock:{seed}").randint(EARLY, RECOVERY)
        learned = row["learner"]
        key = ticket_at(learned["tickets"], clock)
        row["clock"] = dict(time=clock, policy=key, value=self.score(family, regime, seed, learned["records"].get(key))["value"])
        lower, upper = self.oracle_bracket(family, regime, f"evaluation:{seed}")
        floor = self.families[family].baseline
        if not all(map(isfinite, (lower, upper))) or not floor <= lower <= upper <= 1:
            raise ValueError("the independent comparison returned an invalid oracle bracket")
        row["attainable_oracle"] = dict(lower=lower, upper=upper)
        cycle = [c for c in learned["cycles"] if c.get("feedback_bound") is not None and c["finish"] <= row["cutoff"]]
        records = learned["records"]
        row["mechanism"].update(
            feedback_offered=bool(cycle), dual_certificate=any(min(c["ordinary_bound"], c["feedback_bound"]) > 0 for c in cycle),
            switch_supported=any(c.get("relative") and c["relative"]["disagreement_time"] is not None for c in cycle),
            feedback_at_clock=uses_equilibrium(records.get(key)),
            feedback_at_cutoff=uses_equilibrium(records.get(row["checkpoints"][str(RECOVERY)]["policy"])),
            feedback_at_initial=uses_equilibrium(records.get(learned["initial"])),
        )
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        if not cell["qualified"]:
            cell["control_pass"] = cell["exposed"] == cell["task_commands"] == 0 and max(cell["harm_upper"], cell["paid_harm_upper"]) <= .05
            return cell
        floor = self.families[family].baseline
        feasible = [r["attainable_oracle"]["lower"] for r in rows]
        upper = [r["attainable_oracle"]["upper"] for r in rows]
        tail = ALPHA_GAIN / (3 * 2 * 2 * self.qualified)
        for checkpoint, values in (("final", [r["checkpoints"][str(RECOVERY)]["value"] for r in rows]),
                                   ("clock", [r["clock"]["value"] for r in rows])):
            cell[f"{checkpoint}_value"] = mean(values)
            cell[f"{checkpoint}_oracle_fraction_lower_point"] = (mean(values) - floor) / (mean(upper) - floor) if mean(upper) > floor else None
            for target in (80, 90):
                bounds = oracle_compare(values, feasible, upper, floor, target / 100, tail)
                prefix = f"{checkpoint}_oracle_{target}"
                cell.update({f"{prefix}_pass": bounds.certified, f"{prefix}_shortfall": bounds.shortfall,
                             f"{prefix}_margin_lower": bounds.target_margin_lower, f"{prefix}_margin_upper": bounds.target_margin_upper,
                             f"{prefix}_feasible_gain_lower": bounds.feasible_gain_lower})
        for field in ("feedback_offered", "dual_certificate", "switch_supported", "feedback_at_clock", "feedback_at_cutoff",
                      "feedback_at_initial"):
            cell[field] = sum(r["mechanism"][field] for r in rows)
        return cell


def assessment(cells):
    qualifying = [c for c in cells if c["qualified"]]
    controls = [c for c in cells if not c["qualified"]]
    joint = {target: sum(c["risk_pass"] and c[f"final_oracle_{target}_pass"] and c[f"clock_oracle_{target}_pass"]
                         for c in qualifying) for target in (80, 90)}
    preserved = sum(c["preserved"] for c in qualifying)
    passed_controls = sum(c["control_pass"] for c in controls)
    return dict(qualified=len(qualifying), joint_80=joint[80], joint_90=joint[90], preserved=preserved,
                controls=len(controls), control_pass=passed_controls,
                passed=bool(qualifying and joint[80] == preserved == len(qualifying) and passed_controls == len(controls)))
