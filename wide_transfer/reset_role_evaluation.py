"""Score policy access with matched role schedules and independent service trials."""

from random import Random
from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.monitored_composition_evaluation import Evaluation as PolicyEvaluation
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY, RECOVERY, SAMPLE_OFFSETS, SWITCH
from wide_transfer.predictable_roles import bound
from wide_transfer.reset_role_schedule import ARMS, HIGH_PROBABILITY, add_roles, assignment, status
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS, PHASES


ADVANTAGE = .025


class RoleController:
    """On a fresh request, match the offered operational policy or serve the reference."""

    def __init__(self, reference, candidate, environment, rng, arm, trusted):
        if reference.guards or candidate.guards:
            raise ValueError("the reset selector requires frozen controllers without pathwise guards")
        self.policies = reference, candidate
        self.fallback, self.guards = reference.fallback, {}
        self.environment, self.rng, self.arm, self.trusted = environment, rng, arm, trusted
        self.representation = self

    def start(self, observation):
        probability = assignment(self.arm, self.environment.reset_signal, self.trusted)
        branch = int(self.rng.random() < probability)
        return branch, self.policies[branch].representation.start(observation)

    def advance(self, context, action, observation):
        branch, previous = context
        return branch, self.policies[branch].representation.advance(previous, action, observation)

    def action(self, context, remaining, abort=False):
        branch, previous = context
        return self.policies[branch].action(previous, remaining, abort)


def schedule(seed):
    switch = Random(f"change:{seed}").randint(*SWITCH)
    return switch, (switch + Random(f"sample:{seed}").randrange(*SAMPLE_OFFSETS), switch + RECOVERY)


def paired_lower(values, tail):
    return 2. * lower_mean([(1. + value) / 2. for value in values], tail) - 1.


class Evaluation(PolicyEvaluation):
    def offer(self, family, regime, seed, plan, trusted, arm):
        native = self.construct(family, regime, 0, f"assessment:{seed}")
        try:
            reference = DeadlineController(self.reference(native))
            choices = Random(f"fresh-roles:{seed}")
            policy = RoleController(reference, controller(reference, plan), native, choices, arm, trusted)
            world, cap = CheckedTrials(native), native.interface.horizon + 1
            values, changed = [], []
            for _ in range(ASSESSMENT_RESETS):
                trial = episode(world, world.spent + cap, policy)
                values.append(self.raw_return(native, trial))
                changed.append(changed_decision(trial, reference))
            if native.blocked or any(not 0 <= value <= 1 for value in values):
                raise ValueError("operational assessment violated the payout or command contract")
            return dict(value=mean(values), minimum=min(values), harm=values[0] < world.interface.fixed_retreat,
                        exposed=changed[0], displacement=mean(changed))
        finally:
            native.close()

    def case(self, family, regime, draw):
        seed = f"{self.namespace}:{family}:{draw}"
        switch, clocks = schedule(seed)
        native = self.construct(family, regime, switch, f"training:{seed}")
        try:
            learned = add_roles(native, self.reference(native), seed, self.enforced_floor(family, regime),
                                lambda trial: self.raw_return(native, trial))
        finally:
            native.close()
        row = dict(family=family, regime=regime, draw=draw, switch=switch, clocks=clocks, learned=learned)
        if learned["refused"]:
            return row
        baseline = self.assess(family, regime, seed)
        witness = self.assess(family, regime, seed, is_witness=True)["value"]
        assessed = {}
        outcomes = {}
        for phase, clock in zip(PHASES, clocks, strict=True):
            plan, trusted = status(learned, clock)
            scores = {}
            for arm in ARMS:
                key = (plan, trusted if arm == ARMS[1] else (), arm)
                if plan is None:
                    scores[arm] = baseline
                else:
                    if key not in assessed:
                        assessed[key] = self.offer(family, regime, seed, *key)
                    scores[arm] = assessed[key]
            outcomes[phase] = dict(active=plan is not None, trusted=trusted, scores=scores)
        return dict(row, baseline=baseline, witness=witness, outcomes=outcomes)

    def aggregate(self, family, regime, rows):
        spec, n = self.families[family], len(rows)
        if not spec.qualified:
            refused = sum(row["learned"] == dict(refused=True, spent=0) for row in rows)
            upper = upper_binomial(n - refused, n, ALPHA_HARM / self.controls)
            return [dict(family=family, regime=regime, qualified=False, draws=n, refused=refused,
                         refusal_upper=upper, control_pass=refused == n and upper <= .05)]
        cells = len(ARMS) * len(PHASES) * self.qualifying
        harm_tail, gain_tail = ALPHA_HARM / (6 * cells), ALPHA_GAIN / (6 * cells)
        paired_tail = .005 / (len(PHASES) * self.qualifying)
        baseline = [row["baseline"]["value"] for row in rows]
        witnesses = [row["witness"] for row in rows]
        headroom = paired_lower([w - b for w, b in zip(witnesses, baseline, strict=True)], gain_tail)
        learned = [row["learned"] for row in rows]
        paid_upper = upper_binomial(sum(item["paid"] for item in learned), n, harm_tail)
        results = []
        for phase, index in zip(PHASES, range(len(PHASES)), strict=True):
            outcomes = [row["outcomes"][phase] for row in rows]
            limits = [row["clocks"][index] for row in rows]
            availability = sum(outcome["active"] for outcome in outcomes)
            low_values = [outcome["scores"][ARMS[0]]["value"] for outcome in outcomes]
            alarms = sum(any(event["time"] <= clock for event in item["alarms"])
                         for item, clock in zip(learned, limits, strict=True))
            for arm in ARMS:
                scores = [outcome["scores"][arm] for outcome in outcomes]
                values = [score["value"] for score in scores]
                masks = [item["roles"][arm] for item in learned]
                losses = [tuple(p for time, p in mask["raw_losses"] if time <= clock)
                          for mask, clock in zip(masks, limits, strict=True)]
                maximum = LIVE_PROBABILITY if arm == ARMS[0] else HIGH_PROBABILITY
                risk = bound(losses, maximum, 2, harm_tail)
                direct = sum(any(time <= clock for time in mask["operational_losses"])
                             for mask, clock in zip(masks, limits, strict=True))
                exposed = sum(score["exposed"] for score in scores)
                raw = upper_binomial(sum(score["harm"] for score in scores), n, harm_tail)
                conditional = upper_binomial(sum(score["harm"] and score["exposed"] for score in scores), exposed, harm_tail)
                shadow = sum(item["shadow_episodes"] for item in learned)
                gain = mean(values) - mean(baseline)
                deltas = [value - low for value, low in zip(values, low_values, strict=True)]
                result = dict(family=family, regime=regime, qualified=True, phase=phase, arm=arm, draws=n,
                              active=availability, trusted_active=sum(bool(outcome["trusted"]) for outcome in outcomes),
                              value=mean(values), reference=mean(baseline), witness=mean(witnesses), gain=gain,
                              gain_lower=paired_lower([value - b for value, b in zip(values, baseline, strict=True)], gain_tail),
                              feasible_gain_lower=headroom, paired_gain=mean(deltas), paired_lower=paired_lower(deltas, paired_tail),
                              shadow_episodes=shadow, expected_operational_fraction=sum(mask["assignment_total"] for mask in masks)
                              / shadow if shadow else 0.,
                              direct_operational_losses=direct, direct_operational_harm_upper=upper_binomial(direct, n, harm_tail),
                              operational_harm=risk.mean, operational_harm_upper=risk.upper, first_reset_risk_upper=raw,
                              conditional_upper=conditional, paid_upper=paid_upper, exposed=exposed,
                              risk_pass=conditional is not None and max(conditional, raw, risk.upper, paid_upper) <= .05,
                              false_alarm_upper=upper_binomial(alarms, n, harm_tail) if regime == "stationary" else None)
                for target in (80, 90):
                    ratio = target / 100
                    margin = paired_lower([value - b - ratio * (1. - b)
                                           for value, b in zip(values, baseline, strict=True)], gain_tail)
                    deficit = paired_lower([ratio * (w - b) - (value - b)
                                            for value, b, w in zip(values, baseline, witnesses, strict=True)], gain_tail)
                    result[f"oracle_{target}"] = headroom > 0 and margin >= 0.
                    result[f"oracle_{target}_shortfall"] = headroom > 0 and deficit > 0.
                results.append(result)
        return results


def verdict(cells):
    controls = [cell for cell in cells if not cell["qualified"]]
    target = [cell for cell in cells if cell["qualified"] and cell["arm"] == ARMS[1]]
    conditions = {(cell["family"], cell["regime"]) for cell in target if cell["regime"] != "aliased"}
    joint = {threshold: sum(all(cell["risk_pass"] and cell[f"oracle_{threshold}"] for cell in target
                               if (cell["family"], cell["regime"]) == condition) for condition in conditions)
             for threshold in (80, 90)}
    edits = {cell["family"] for cell in target if cell["phase"] == PHASES[0] and cell["regime"] not in ("stationary", "aliased")
             and cell["risk_pass"] and cell["paired_lower"] >= ADVANTAGE}
    stationary = [cell for cell in target if cell["regime"] == "stationary" and cell["phase"] == PHASES[-1]]
    silent = [cell for cell in target if cell["regime"] == "aliased" and cell["phase"] == PHASES[-1]]
    silent_pass = sum(cell["operational_harm_upper"] <= .05 for cell in silent)
    stationary_pass = sum(cell["false_alarm_upper"] <= .05 for cell in stationary)
    control_pass = sum(cell["control_pass"] for cell in controls)
    return dict(conditions=len(conditions), joint_80=joint[80], joint_90=joint[90], early_advantage_families=len(edits),
                stationary_pass=stationary_pass, alias_safety_pass=silent_pass, controls=len(controls), control_pass=control_pass,
                passed=joint[80] == len(conditions) and len(edits) >= 2 and stationary_pass == len(stationary)
                and silent_pass == len(silent) and control_pass == len(controls))
