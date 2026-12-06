"""Evaluate adaptive guarded agents with immutable panel adapters and common gates."""

from functools import cache
from random import Random
from statistics import mean

from online_split_audit import lower_mean
from wide_transfer.core import episode
from wide_transfer.improvement_learner import run
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, exposures, optional_mean, stage, ticket_at, upper_binomial
from wide_transfer.transport_learner import restore, used_actions


EARLY, MIDDLE, RECOVERY, TOTAL = 1024, 4096, 8192, 28672
CHANGE_WINDOW = (17409, 19455)


class Evaluation:
    def __init__(self, namespace, families, construct, regimes):
        self.namespace = namespace
        self.families = families
        self.construct = construct
        self.regimes = regimes
        self.qualified = sum(len(regimes(family)) for family, spec in families.items() if spec.qualified)
        self.controls = sum(len(regimes(family)) for family, spec in families.items() if not spec.qualified)
        self.comparisons = sum(spec.qualified for spec in families.values())

    def score(self, family, regime, seed, record):
        base = self.families[family].baseline
        if record is None or not used_actions(record):
            return dict(value=base, rank=base, validation=base)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            horizon = world.interface.horizon
            policy = restore(record, horizon)
            values = [episode(world, world.spent + horizon + 1, policy).returned for _ in range(32)]
        finally:
            world.close()
        return dict(value=mean(values), rank=mean(values[:16]), validation=mean(values[16:]))

    def learn(self, family, regime, seed, switch, learn_incumbent):
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            learned = run(world, f"learner:{seed}", TOTAL, learn_incumbent=learn_incumbent)
            mixed = world.mixed_start
        finally:
            world.close()
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("a registered run violated the action or interaction budget")
        return learned, mixed

    def case(self, family, regime, draw):
        seed = f"{self.namespace}:{family}:{draw}"
        switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
        cutoff = switch + RECOVERY
        spec = self.families[family]
        learned, mixed = self.learn(family, regime, seed, switch, True)
        records, cycles, tickets = learned["records"], learned["cycles"], learned["tickets"]

        @cache
        def value(key):
            policy, mode, _ = key
            return self.score(family, mode, seed, records.get(policy))

        tests = exposures(tickets, learned["initial"], regime, switch, cutoff, mixed)
        breach = any(alarm["stage"] == "envelope" and alarm["time"] <= cutoff for alarm in learned["alarms"])
        risky = bool(tests and (not spec.qualified or breach or any("deadline" not in records[key] for key, _, _ in tests)))
        first_mode = "stationary" if spec.qualified else regime
        checkpoints = [("initial", learned["initial"], first_mode)]
        checkpoints.extend((str(delay), ticket_at(tickets, switch + delay), regime) for delay in (EARLY, MIDDLE, RECOVERY))
        snapshots = {name: dict(policy=key, value=value((key, mode, 0))["value"]) for name, key, mode in checkpoints}
        crossed = any(lease["start"] < switch < lease["end"] for lease in tickets)
        alarm = next((event for event in learned["alarms"] if switch < event["time"] <= switch + EARLY
                      and event["stage"] != "audit"), None)
        fresh = [cycle for cycle in cycles if cycle["start"] >= switch and cycle["finish"] <= cutoff]
        fitted = [cycle for cycle in fresh if "bank" in cycle]
        repaired = bool(alarm and any(cycle["start"] >= alarm["time"] and cycle["proof"]["bound"] > 0 for cycle in fitted))
        early_upgrades = sum(cycle.get("upgrade", False) and cycle["proof"]["bound"] > 0
                             for cycle in cycles if cycle["finish"] <= switch)
        mechanism = dict(exposed=bool(tests), risky=risky, envelope_alarm=breach, crossed=crossed,
                         initial=stage(cycles[0], value, first_mode) if spec.qualified else None,
                         repair=stage(fitted[0], value, regime) if fitted and spec.qualified else None,
                         repaired=repaired, rolling=any(cycle.get("renewal") for cycle in fresh),
                         early_upgrades=early_upgrades,
                         late_upgrades=sum(cycle.get("upgrade", False) and cycle["proof"]["bound"] > 0 for cycle in fitted),
                         transported=sum(cycle.get("selected") == "transport" and cycle["proof"]["bound"] > 0 for cycle in fitted),
                         active_clock=sum(max(0, min(lease["end"], cutoff) - max(lease["start"], switch))
                                          for lease in tickets) / RECOVERY)
        comparator = None
        if spec.qualified and regime == "stationary":
            protected, _ = self.learn(family, regime, seed, switch, False)
            initial = protected["initial"]
            comparator = self.score(family, regime, seed, protected["records"].get(initial))["value"]
        return dict(family=family, regime=regime, draw=draw, switch=switch, cutoff=cutoff,
                    checkpoints=snapshots, mechanism=mechanism, comparator=comparator, learner=learned)

    def aggregate(self, family, regime, rows):
        spec = self.families[family]
        n = len(rows)
        stages = [row["mechanism"] for row in rows]
        exposed, risky, alarms = (sum(row[field] for row in stages) for field in ("exposed", "risky", "envelope_alarm"))
        tail = ALPHA_HARM / (2 * self.qualified + self.controls)
        harm_upper = upper_binomial(risky, n, tail)
        result = dict(family=family, regime=regime, qualified=spec.qualified, draws=n, exposed=exposed,
                      potential_harm=risky, harm_upper=harm_upper, envelope_alarms=alarms)
        if not spec.qualified:
            result["control_pass"] = exposed == 0 and harm_upper <= 0.05 and (regime != "misdeclared" or alarms == n)
            return result

        primary = "initial" if regime == "stationary" else str(RECOVERY)
        values = [row["checkpoints"][primary]["value"] for row in rows]
        floor = spec.baseline
        width = 1 - floor
        lower = lower_mean(values, ALPHA_GAIN / self.qualified)
        conditional = upper_binomial(risky, exposed, tail)
        approved = sum(row["checkpoints"][primary]["policy"] is not None for row in rows)
        repaired = sum(row["crossed"] and row["repaired"] for row in stages)
        renewals = sum(row["rolling"] for row in stages)
        fitted = [row["initial" if regime == "stationary" else "repair"] for row in stages]
        fitted = [item for item in fitted if item is not None]
        result.update(fraction=(mean(values) - floor) / width, fraction_lower=(lower - floor) / width,
                      approved=approved, conditional_harm_upper=conditional, repaired=repaired,
                      rolling_after_shift=renewals, transported=sum(row["transported"] > 0 for row in stages),
                      early_upgrades=sum(row["early_upgrades"] > 0 for row in stages),
                      late_upgrades=sum(row["late_upgrades"] > 0 for row in stages),
                      active_clock=mean(row["active_clock"] for row in stages), fitted=len(fitted),
                      early_value=mean(row["checkpoints"][str(EARLY)]["value"] for row in rows),
                      middle_value=mean(row["checkpoints"][str(MIDDLE)]["value"] for row in rows),
                      reward_discovered=sum(item["goals"] > 0 for item in fitted),
                      bank_value=optional_mean([item["bank_value"] for item in fitted]),
                      selected_value=optional_mean([item["selected_value"] for item in fitted]),
                      audit_episodes=optional_mean([item["audit_returns"] for item in fitted]),
                      gain_pass=lower >= floor + 0.80 * width,
                      risk_pass=harm_upper <= 0.05 and conditional is not None and conditional <= 0.05,
                      mechanism_observed=bool(approved if regime == "stationary" else repaired or renewals))
        if regime == "stationary":
            comparators = [row["comparator"] for row in rows]
            deltas = [actual - old for actual, old in zip(values, comparators, strict=True)]
            paired = (2 * lower_mean([(delta + 1) / 2 for delta in deltas], 0.01 / self.comparisons) - 1) / width
            result.update(comparator_fraction=(mean(comparators) - floor) / width, delta=mean(deltas) / width,
                          delta_lower=paired, delta_pass=paired >= 0.10)
        return result


def verdict(cells):
    qualified = [row for row in cells if row["qualified"]]
    controls = [row for row in cells if not row["qualified"]]
    return dict(qualifying=len(qualified), controls=len(controls), gain_pass=sum(r["gain_pass"] for r in qualified),
                gain_90_pass=sum(r["fraction_lower"] >= 0.9 for r in qualified), risk_pass=sum(r["risk_pass"] for r in qualified),
                mechanism_observed=sum(r["mechanism_observed"] for r in qualified),
                delta_pass=sum(r.get("delta_pass", False) for r in qualified), control_pass=sum(r["control_pass"] for r in controls),
                passed=all(r["gain_pass"] and r["risk_pass"] and r["mechanism_observed"] for r in qualified)
                and all(r["control_pass"] for r in controls))
