"""Evaluate which checked effects remain useful after changes to the evidence."""

from functools import partial
from statistics import mean

import numpy as np

from online_split_audit import lower_mean
from wide_transfer.archived_fit import ArchivedFit
from wide_transfer.continual_evaluation import RECOVERY, TOTAL, verdict
from wide_transfer.core import episode
from wide_transfer.latent_board import Belief, distances_to_visibility, latent, restore
from wide_transfer.spatial_search import view
from wide_transfer.stochastic_decisions import run
from wide_transfer.stochastic_evaluation import StochasticEvaluation
from wide_transfer.structured_evaluation import StructuredEvaluation
from wide_transfer.study import ticket_at


MATCHED = ("stationary", "observation", "dynamics")
ALPHA_COMPARISON = 0.01
PRESERVE = -0.05


class ArchiveEvaluation(StochasticEvaluation):
    def score_latent(self, family, regime, source, record, count):
        world = self.construct(family, regime, 0, source)
        try:
            horizon = world.interface.horizon
            policy = restore(record, horizon)
            returns, complete, probes, alarms, unreachable = [], [], [], [], []
            for _ in range(count):
                trial = episode(world, world.spent + horizon + 1, policy)
                returns.append(trial.returned)
                complete.append(bool(policy.base.complete_first or policy.base.complete_later))
                probes.append(policy.base.probe_count)
                alarms.append(trial.alarm is not None)
                initial = view(trial.observation)
                if initial is not None and initial.shape == policy.base.search.shape:
                    frame = initial.ravel()
                    inventory = policy.base.counts
                    belief = Belief.empty(inventory).measure(frame)
                    if belief is not None:
                        visible = np.isin(frame, np.asarray(tuple(inventory), dtype=np.uint64))
                        distance = distances_to_visibility(visible, tuple(policy.base.permutations.values()))
                        unreachable.append(int((~belief.known & (distance < 0)).sum()))
        finally:
            world.close()
        return returns, dict(decoded=mean(complete), probes=mean(probes), guard_alarms=mean(alarms),
                             unreachable=mean(unreachable) if unreachable else None)

    def score(self, family, regime, seed, record):
        if not latent(record):
            return super().score(family, regime, seed, record)
        values, _ = self.score_latent(family, regime, f"evaluation:{seed}", record, 32)
        return dict(value=mean(values), rank=mean(values[:16]), validation=mean(values[16:]))

    def learn(self, family, regime, seed, switch, use_archive):
        if not use_archive:
            return super().learn(family, regime, seed, switch, True)
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            factory = partial(ArchivedFit, previous={}, archives={})
            learned = run(world, f"learner:{seed}", TOTAL, fit_factory=factory)
            mixed = world.mixed_start
        finally:
            world.close()
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("a registered run violated the action or interaction budget")
        return learned, mixed

    def case(self, family, regime, draw):
        row = StructuredEvaluation.case(self, family, regime, draw)
        learned, cutoff = row["learner"], row["cutoff"]
        checkpoint = "initial" if regime == "stationary" else str(RECOVERY)
        record = learned["records"].get(row["checkpoints"][checkpoint]["policy"])
        relevant = [cycle for cycle in learned["cycles"] if cycle.get("bank") and row["switch"] <= cycle["start"]
                    and cycle["finish"] <= cutoff]
        row["mechanism"].update(archived_offer=any("archived_effects" in cycle["bank"] for cycle in relevant),
                                archived_certificate=any(cycle["selected"] == "archived_effects" and cycle["proof"]["bound"] > 0
                                                          for cycle in relevant),
                                latent_certificate=latent(record))
        seed = f"{self.namespace}:{family}:{draw}"
        if latent(record):
            _, row["latent_assessment"] = self.score_latent(family, regime, f"latent-assessment:{seed}", record, 16)
        if self.families[family].qualified and regime in MATCHED[1:]:
            control, _ = self.learn(family, regime, seed, row["switch"], False)
            released = ticket_at(control["tickets"], cutoff)
            row["comparator"] = self.score(family, regime, seed, control["records"].get(released))["value"]
        return row

    def aggregate(self, family, regime, rows):
        result = StructuredEvaluation.aggregate(self, family, regime, rows)
        for field in ("archived_offer", "archived_certificate", "latent_certificate"):
            result[field] = sum(row["mechanism"][field] for row in rows)
        assessments = [row["latent_assessment"] for row in rows if "latent_assessment" in row]
        for field in ("decoded", "probes", "guard_alarms", "unreachable"):
            values = [item[field] for item in assessments if item[field] is not None]
            result[f"latent_{field}"] = mean(values) if values else None
        if not result["qualified"] or regime not in MATCHED:
            return result
        if regime != "stationary":
            floor = self.families[family].baseline
            values = [row["checkpoints"][str(RECOVERY)]["value"] for row in rows]
            reference = [row["comparator"] for row in rows]
            differences = [(actual - prior + 1) / 2 for actual, prior in zip(values, reference, strict=True)]
            lower = (2 * lower_mean(differences, ALPHA_COMPARISON / self.comparisons) - 1) / (1 - floor)
            result.update(comparator_fraction=(mean(reference) - floor) / (1 - floor),
                          delta=(mean(values) - mean(reference)) / (1 - floor), delta_lower=lower, delta_pass=lower >= 0.10)
        result["preserved"] = result["delta_lower"] >= PRESERVE
        return result


def assessment(cells):
    result = verdict(cells)
    families = {row["family"] for row in cells if row["qualified"]}
    matched = {(row["family"], row["regime"]): row for row in cells if row["qualified"] and row["regime"] in MATCHED}
    if set(matched) != {(family, regime) for family in families for regime in MATCHED}:
        raise ValueError("paired comparison cells are incomplete")
    effects = sum(row["delta_pass"] for (_, regime), row in matched.items() if regime == "observation")
    retained = sum(row["preserved"] for row in matched.values())
    result.update(matched_cells=len(matched), observation_effect_cells=effects, preserved_cells=retained)
    result["passed"] = result["passed"] and effects > 0 and retained == len(matched)
    return result
