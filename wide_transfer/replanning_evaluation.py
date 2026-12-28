"""Assess inverse effects and monitored local replies within the frozen learner."""

from functools import partial
from statistics import mean

import numpy as np

from online_split_audit import lower_mean
from wide_transfer.archived_evaluation import ArchiveEvaluation, assessment as archive_assessment
from wide_transfer.archived_fit import ArchivedFit
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.inverse_fit import InverseFit, uses_inverse
from wide_transfer.latent_board import Belief, distances_to_visibility
from wide_transfer.replanning_fit import ReplanningFit, restore, uses_replanning
from wide_transfer.spatial_search import view
from wide_transfer.stochastic_decisions import run
from wide_transfer.study import ALPHA_GAIN, ticket_at


class ReplanningEvaluation(ArchiveEvaluation):
    def __init__(self, namespace, families, construct, regimes, oracle_upper=None):
        super().__init__(namespace, families, construct, regimes)
        self.oracle_upper = oracle_upper

    def run_fit(self, family, regime, seed, switch, fit):
        world = self.construct(family, regime, switch, f"training:{seed}")
        try:
            factory = partial(fit, previous={}, archives={})
            learned = run(world, f"learner:{seed}", TOTAL, fit_factory=factory)
            if learned["spent"] != TOTAL or learned["blocked"]:
                raise ValueError("a registered replanning run violated the action or interaction budget")
            return learned, world.mixed_start
        finally:
            world.close()

    def learn(self, family, regime, seed, switch, use_archive):
        fit = ReplanningFit if use_archive else ArchivedFit
        return self.run_fit(family, regime, seed, switch, fit)

    def score(self, family, regime, seed, record):
        if not uses_inverse(record) and not uses_replanning(record):
            return super().score(family, regime, seed, record)
        world = self.construct(family, regime, 0, f"evaluation:{seed}")
        try:
            horizon = world.interface.horizon
            controller = restore(record, horizon)
            values = [episode(world, world.spent + horizon + 1, controller).returned for _ in range(32)]
        finally:
            world.close()
        return dict(value=mean(values), rank=mean(values[:16]), validation=mean(values[16:]))

    def score_latent(self, family, regime, source, record, count):
        if not uses_inverse(record):
            return super().score_latent(family, regime, source, record, count)
        world = self.construct(family, regime, 0, source)
        values, decoded, probes, contradictions, unreachable = [], [], [], [], []
        try:
            horizon = world.interface.horizon
            controller = restore(record, horizon)
            model = controller.base
            inventory = model.counts
            visible_labels = np.asarray(tuple(inventory), dtype=np.uint64)
            for _ in range(count):
                trial = episode(world, world.spent + horizon + 1, controller)
                values.append(trial.returned)
                decoded.append(bool(model.complete_first or model.complete_later))
                probes.append(model.probe_count)
                contradictions.append(trial.alarm is not None)
                initial = view(trial.observation)
                if initial is None or initial.shape != model.search.shape:
                    continue
                frame = initial.ravel()
                belief = Belief.empty(inventory).measure(frame)
                if belief is None:
                    continue
                visible = np.isin(frame, visible_labels)
                distance = distances_to_visibility(visible, tuple(model.permutations.values()))
                unreachable.append(int((~belief.known & (distance < 0)).sum()))
        finally:
            world.close()
        return values, dict(decoded=mean(decoded), probes=mean(probes), guard_alarms=mean(contradictions),
                            unreachable=mean(unreachable) if unreachable else None)

    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        learner = row["learner"]
        cutoff = row["cutoff"]
        key = row["checkpoints"]["initial" if regime == "stationary" else str(RECOVERY)]["policy"]
        record = learner["records"].get(key)
        evidence_start, evidence_end = (0, BUDGET.initial) if regime == "stationary" else (row["switch"], cutoff)
        bank = [cycle.get("bank", {}) for cycle in learner["cycles"]
                if evidence_start <= cycle["start"] <= cycle["finish"] <= evidence_end]
        events = [alarm for alarm in learner["alarms"] if row["switch"] <= alarm["time"] <= cutoff]
        row["mechanism"].update(inverse_live=uses_inverse(record), replanner_live=uses_replanning(record),
                                inverse_offered=any({"inverse_spatial", "inverse_archived"} & names.keys() for names in bank),
                                replanner_offered=any({"replan_spatial", "replan_archived"} & names.keys() for names in bank),
                                frequency_alarm=any(alarm["stage"] == "response_frequency" for alarm in events))
        row["inverse_comparator"] = None
        if self.families[family].qualified and regime == "dynamics":
            seed = f"{self.namespace}:{family}:{draw}"
            inverse, _ = self.run_fit(family, regime, seed, row["switch"], InverseFit)
            release = ticket_at(inverse["tickets"], cutoff)
            row["inverse_comparator"] = self.score(family, regime, seed, inverse["records"].get(release))["value"]
        row["oracle_upper"] = None
        if self.families[family].qualified:
            upper = self.oracle_upper(family, regime, draw) if self.oracle_upper is not None else 1.0
            if not self.families[family].baseline <= upper <= 1:
                raise ValueError("a registered oracle upper bound lies outside the permitted gain range")
            row["oracle_upper"] = upper
        return row

    def aggregate(self, family, regime, rows):
        cell = super().aggregate(family, regime, rows)
        for field in ("inverse_live", "replanner_live", "inverse_offered", "replanner_offered", "frequency_alarm"):
            cell[field] = sum(row["mechanism"][field] for row in rows)
        if not cell["qualified"]:
            return cell
        floor = self.families[family].baseline
        width = 1 - floor
        stage = "initial" if regime == "stationary" else str(RECOVERY)
        fresh = [row["checkpoints"][stage]["value"] for row in rows]
        upper = [row["oracle_upper"] for row in rows]
        denominator = mean(upper) - floor
        cell["oracle_upper_gain"] = denominator
        cell["oracle_fraction"] = (mean(fresh) - floor) / denominator if denominator > 0 else None
        for target in (80, 90):
            fraction = target / 100
            length = 1 + fraction * width
            scaled = [(value - fraction * (oracle - floor) + fraction * width) / length
                      for value, oracle in zip(fresh, upper, strict=True)]
            tail = ALPHA_GAIN / (2 * self.qualified)
            lower = length * lower_mean(scaled, tail) - floor - fraction * width
            cell[f"oracle_margin_{target}_lower"] = lower
            cell[f"oracle_{target}_pass"] = denominator > 0 and lower >= 0
        if regime == "dynamics":
            old = [r["inverse_comparator"] for r in rows]
            scaled = [(value - comparator + 1) / 2 for value, comparator in zip(fresh, old, strict=True)]
            tail = 0.01 / sum(spec.qualified for spec in self.families.values())
            bound = (2 * lower_mean(scaled, tail) - 1) / width
            cell.update(replan_lift=(mean(fresh) - mean(old)) / width, replan_lower=bound, replan_pass=bound >= 0.10)
        return cell


def assessment(cells):
    verdict = archive_assessment(cells)
    qualified = [cell for cell in cells if cell["qualified"]]
    verdict["oracle_80_pass"] = sum(cell["oracle_80_pass"] for cell in qualified)
    verdict["oracle_90_pass"] = sum(cell["oracle_90_pass"] for cell in qualified)
    verdict["replan_effect_cells"] = sum(bool(cell.get("replan_pass")) for cell in cells)
    verdict["absolute_pass"] = bool(qualified) and all(cell["oracle_80_pass"] and cell["risk_pass"]
                                                       and cell["mechanism_observed"] for cell in qualified)
    verdict["passed"] = (verdict["absolute_pass"] and verdict["control_pass"] == verdict["controls"]
                         and verdict["preserved_cells"] == verdict["matched_cells"]
                         and verdict["observation_effect_cells"] > 0)
    return verdict
