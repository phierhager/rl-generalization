"""Measure fixed-count response repair and safety at two independent recovery clocks."""

from functools import partial
from random import Random
from statistics import mean
from unittest.mock import patch

from online_split_audit import lower_mean
from wide_transfer import checked_progress_evaluation
from wide_transfer.checked_progress_evaluation import CheckedProgressEvaluation
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY
from wide_transfer.core import episode
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ARMS
from wide_transfer.oracle_bracket import compare as oracle_compare
from wide_transfer.partial_transport_live import ARMS_REPAIR, run
from wide_transfer.partial_transport_policy import kind, restore
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, ticket_at, upper_binomial
from wide_transfer.transport_learner import CheckedTrials


CHECKPOINTS = ("sampled", "final")
DRAW_COUNT = 256


class PartialTransportEvaluation(CheckedProgressEvaluation):
    def learn_arm(self, family, regime, seed, switch, repair_arm):
        with patch.object(checked_progress_evaluation, "run", partial(run, repair_arm=repair_arm)):
            return super().learn(family, regime, seed, switch, True, ARMS[1])

    def score(self, family, regime, seed, record):
        if not kind(record):
            return dict(super().score(family, regime, seed, record), substitution=0.0)
        source = expose_public(self.construct(family, regime, 0, f"evaluation:{seed}"))
        try:
            world = CheckedTrials(source)
            interface = world.interface
            policy = restore(record, interface)
            cap = interface.horizon + 1
            trials = [episode(world, world.spent + cap, policy) for _ in range(ASSESSMENT_RESETS)]
            if source.blocked:
                raise ValueError("the saved response repair requested an unavailable command")
        finally:
            source.close()
        changes, decisions = 0, 0
        for trial in trials:
            context = policy.representation.start(trial.observation)
            for remaining, action, result in trial.trace:
                if remaining > 1:
                    decisions += 1
                    changes += action != policy.base.incumbent.action(context.history, remaining)
                context = policy.representation.advance(context, action, result.observation)
        protected = [trial.trace[-1][1] != interface.fallback and trial.returned == interface.fixed_retreat for trial in trials]
        values = [trial.returned for trial in trials]
        return dict(value=mean(values), floor_dependent=sum(protected), substitution=changes / decisions if decisions else 0.0)

    def case(self, family, regime, draw):
        seed = f"{self.namespace}:{family}:{draw}"
        switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
        sampled = switch + Random(f"independent-recovery-clock:{seed}").randint(EARLY, RECOVERY)
        clocks = {"sampled": sampled, "final": switch + RECOVERY}
        qualified = self.families[family].qualified
        oracle = self.oracle_bracket(family, regime, f"evaluation:{seed}") if qualified else None
        outcomes = {}
        for arm in ARMS_REPAIR:
            learned, mixed = self.learn_arm(family, regime, seed, switch, arm)
            records, tickets = learned["records"], learned["tickets"]
            releases = [ticket for ticket in tickets if ticket["start"] < ticket["end"]]
            breach = any(event["stage"] == "envelope" for event in learned["alarms"])
            keys = {check: ticket_at(tickets, time) for check, time in clocks.items()} if qualified else {}
            scores = {key: self.score(family, regime, seed, records.get(key)) for key in dict.fromkeys(keys.values())}
            repairs = [entry for entry in learned["cycles"] if entry.get("response_transport") and switch <= entry["start"]
                       and entry["finish"] <= clocks["final"]]
            outcomes[arm] = dict(
                initial=learned["initial"], spent=learned["spent"], blocked=learned["blocked"], paid=learned["paid"],
                exposed=bool(releases), risky=bool(releases and (breach or not qualified
                                  or any("deadline" not in records[ticket["policy"]] for ticket in releases))),
                breach=breach, mixed=mixed, early_alarm=any(switch < event["time"] <= switch + EARLY
                                                           for event in learned["alarms"] if event["stage"] != "audit"),
                repairs=len(repairs), offered=sum(bool(entry.get("substitution_offered")) for entry in repairs),
                mixtures=sum(entry["proof"]["bound"] > 0 and kind(records.get(entry["policy"])) for entry in repairs),
                assessment={check: dict(scores[key], policy=key) for check, key in keys.items()})
        if len({outcome["initial"] for outcome in outcomes.values()}) != 1:
            raise ValueError("the paired learners diverged before response repair")
        return dict(family=family, regime=regime, draw=draw, oracle=oracle, clocks=clocks, switch=switch, arms=outcomes)

    def aggregate_pair(self, family, regime, rows):
        spec = self.families[family]
        width = 1 - spec.baseline
        n = len(rows)
        harm_tail = ALPHA_HARM / (2 * (3 * self.qualified + 2 * self.controls))
        gain_tail = ALPHA_GAIN / (2 * len(CHECKPOINTS) * 2 * 3 * self.qualified)
        pair_tail = .01 / (3 * len(CHECKPOINTS) * self.qualified)
        summary = []
        for arm in ARMS_REPAIR:
            values = [row["arms"][arm] for row in rows]
            exposed = sum(value["exposed"] for value in values)
            risky = sum(value["risky"] for value in values)
            harm = sum(value["paid"]["loss"] for value in values)
            unsafe = sum(value["risky"] or value["paid"]["loss"] for value in values)
            exposed_unsafe = sum(value["exposed"] and (value["risky"] or value["paid"]["loss"]) for value in values)
            tasks = sum(value["paid"]["task_commands"] for value in values)
            unsafe_upper = upper_binomial(unsafe, n, harm_tail)
            paid_upper = upper_binomial(harm, n, harm_tail)
            conditional = upper_binomial(exposed_unsafe, exposed, harm_tail)
            row = dict(family=family, regime=regime, arm=arm, qualified=spec.qualified, draws=n, exposed=exposed,
                       risky=risky, paid=harm, unsafe_upper=unsafe_upper, paid_harm_upper=paid_upper,
                       conditional_harm_upper=conditional, task_commands=tasks,
                       initial_approved=sum(value["initial"] is not None for value in values),
                       early_alarm=sum(value["early_alarm"] for value in values),
                       repairs=sum(value["repairs"] for value in values), offered=sum(value["offered"] for value in values),
                       mixtures=sum(value["mixtures"] for value in values))
            if not spec.qualified:
                row["control_pass"] = exposed == tasks == 0 and max(paid_upper, unsafe_upper) <= .05
                summary.append(row)
                continue
            feasible, upper = zip(*(entry["oracle"] for entry in rows), strict=True)
            row["risk_pass"] = conditional is not None and max(unsafe_upper, paid_upper, conditional) <= .05
            for check in CHECKPOINTS:
                assessments = [value["assessment"][check] for value in values]
                payouts = [assessment["value"] for assessment in assessments]
                row[f"{check}_value"] = mean(payouts)
                row[f"{check}_released"] = sum(assessment["policy"] is not None for assessment in assessments)
                row[f"{check}_floor_dependent"] = sum(assessment.get("floor_dependent", 0) for assessment in assessments)
                for target in (80, 90):
                    result = oracle_compare(payouts, feasible, upper, spec.baseline, target / 100, gain_tail)
                    row[f"{check}_oracle_{target}"] = result.certified
                    row[f"{check}_oracle_{target}_shortfall"] = result.shortfall
                    row[f"{check}_oracle_{target}_margin_lower"] = result.target_margin_lower
                if arm == ARMS_REPAIR[1]:
                    whole = [entry["arms"][ARMS_REPAIR[0]]["assessment"][check]["value"] for entry in rows]
                    differences = [(a - b) / width for a, b in zip(payouts, whole, strict=True)]
                    changes = [assessment["substitution"] for assessment in assessments]
                    row[f"{check}_paired_gain"] = mean(differences)
                    row[f"{check}_paired_gain_lower"] = 2 * lower_mean([(1 + delta) / 2 for delta in differences], pair_tail) - 1
                    row[f"{check}_substitution"] = mean(changes)
                    row[f"{check}_substitution_lower"] = lower_mean(changes, pair_tail)
            summary.append(row)
        return summary


def verdict(cells):
    qualifying = [cell for cell in cells if cell["qualified"] and cell["arm"] == ARMS_REPAIR[1]]
    controls = [cell for cell in cells if not cell["qualified"]]
    families = {cell["family"] for cell in qualifying}
    joint = {target: [cell for cell in qualifying if cell["risk_pass"] and
                     all(cell[f"{checkpoint}_oracle_{target}"] for checkpoint in CHECKPOINTS)] for target in (80, 90)}
    useful = {cell["family"] for cell in joint[80] if cell["regime"] != "stationary" and
              all(cell[f"{check}_paired_gain_lower"] >= -.05 and cell[f"{check}_substitution_lower"] >= .025
                  for check in CHECKPOINTS)}
    complete = sum(all(cell in joint[80] for cell in qualifying if cell["family"] == family) for family in families)
    return dict(cells=len(qualifying), joint_80=len(joint[80]), joint_90=len(joint[90]), all_law_families=complete,
                useful_families=len(useful), controls=len(controls), passed_controls=sum(cell["control_pass"] for cell in controls),
                passed=len(families) >= 3 and complete == len(families) and len(useful) >= 2
                and bool(controls) and all(cell["control_pass"] for cell in controls))
