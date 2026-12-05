"""Build deterministic candidates and their offline predictions before evaluation."""

from dataclasses import dataclass

import numpy as np

from frontier import MIN_GAIN
from .learner import BUDGETS, METHODS, SEARCH_BUDGETS, candidate_tables, expected_returns, fitted_q, lookahead


@dataclass(frozen=True)
class Case:
    family: str
    split: str
    seed: int
    horizon: int
    lookahead: int = 8
    condition: str = "primary"
    coverage: float = 0.0
    source_evidence: float = 0.5
    experiment: str = "confirmatory"

    @property
    def key(self):
        key = f"{self.family}-{self.split}-{self.seed}-{self.condition}-{self.horizon}-{self.lookahead}"
        return key if self.experiment == "confirmatory" else f"{self.experiment}-{key}"


def score_bank(fit, bank, baseline, include_joint):
    tables = np.concatenate((baseline[None], bank))
    points = expected_returns((fit.nominal,), tables, fit.terminal, fit.initial)[0]
    point_gains = points[1:] - points[0]
    predicted = expected_returns(fit.bootstrap, tables, fit.terminal, fit.initial)
    deviation = predicted[:, 1:] - predicted[:, :1]
    zeros = np.zeros_like(fit.terminal)
    rare_actions = fit.encoding.rare.copy()
    rare_actions[np.arange(len(fit.behavior)), fit.behavior] = False
    horizon = tables.shape[1]
    mass = expected_returns((fit.nominal,), bank, zeros, fit.initial, rare_actions / horizon)[0]
    rarity = expected_returns((fit.nominal,), bank, zeros, fit.initial, fit.neighbors / horizon)[0]
    if not include_joint:
        lower = point_gains
    elif fit.joint:
        values = expected_returns(fit.joint, tables, fit.terminal, fit.initial)
        lower = (values[:, 1:] - values[:, :1]).min(axis=0)
    else:
        lower = np.full(len(bank), -1.0)
    return point_gains, lower, deviation.std(axis=0), mass, rarity


class CandidateSet:
    def __init__(self, case, fit, error_budget=None, include_spaced=True):
        self.case = case
        self.fit = fit
        self.error_budget = error_budget
        self.include_spaced = include_spaced and error_budget is None
        self.baseline = np.broadcast_to(fit.behavior, (case.horizon, len(fit.behavior))).astype(np.uint8)
        self.tables = [self.baseline]
        self.index = {self.baseline.tobytes(): 0}
        self.rows = []
        self.evidence = {}

    def score(self, bank, include_joint=True):
        values = score_bank(self.fit, bank, self.baseline, include_joint)
        if self.error_budget is not None:
            unseen = {table.tobytes(): table for table in bank if table.tobytes() not in self.evidence}
            if unseen:
                evidence = self.error_budget.score(np.stack(list(unseen.values())), self.baseline)
                self.evidence.update(zip(unseen, evidence, strict=True))
        return values

    def record(self, method, generator, budget, table, values, index, **metadata):
        key = table.tobytes()
        if key not in self.index:
            self.index[key] = len(self.tables)
            self.tables.append(table)
        slot = self.index[key]
        point, lower, uncertainty, mass, coverage = (float(value[index]) for value in values)
        score = lower if method in {"joint", "joint_spaced"} else point
        evidence = self.evidence.get(key, {})
        if self.error_budget is not None and not evidence:
            evidence = dict(error_budget=0.0, coherent_budget=0.0, projection_max=0.0,
                            remainder_max=0.0, audit_bias=0.0, audit_unresolved=0.0, standardized_margin=0.0)
        if method == "error_budget_selector":
            score = point - evidence["error_budget"]
        row = dict(
            candidate_id=f"{self.case.key}:{len(self.rows)}", slot=slot, method=method, generator=generator,
            budget=budget, deployed=bool(method != "audit" and slot and score >= MIN_GAIN),
            point_gain=point, joint_margin=lower, model_uncertainty=uncertainty,
            policy_disagreement=self.fit.policy_disagreement, predicted_mass=mass, coverage_score=coverage,
            **evidence, **metadata,
        )
        self.rows.append(row)

    def primary(self):
        case, fit = self.case, self.fit
        proposals = {
            "support_fitted_q": fitted_q(fit, case.horizon, True),
            "pessimistic_fitted_q": fitted_q(fit, case.horizon, False),
            "model": lookahead(fit.nominal, fit.behavior, fit.terminal, case.horizon, case.lookahead),
        }
        zeros = tuple(np.zeros(1) for _ in range(5))
        for budget in BUDGETS:
            self.record("behavior_cloning", "reference", budget, self.baseline, zeros, 0)
            if budget == 0:
                for method in METHODS[1:]:
                    if method == "joint_spaced" and not self.include_spaced:
                        continue
                    self.record(method, method, budget, self.baseline, zeros, 0)
                if self.error_budget is not None:
                    self.record("error_budget_selector", "model", budget, self.baseline, zeros, 0)
                continue
            for generator, (proposal, advantage) in proposals.items():
                bank = candidate_tables(proposal, advantage, fit.behavior, budget, case.seed, False)
                values = self.score(bank)
                nominal_winner = int(values[0].argmax())
                if generator == "model":
                    self.record("nominal_search", generator, budget, bank[nominal_winner], values, nominal_winner)
                    joint_winner = int(values[1].argmax())
                    self.record("joint", generator, budget, bank[joint_winner], values, joint_winner)
                    if self.include_spaced:
                        spaced = candidate_tables(proposal, advantage, fit.behavior, budget, case.seed, True)
                        spaced_values = self.score(spaced)
                        winner = int(spaced_values[1].argmax())
                        self.record("joint_spaced", generator, budget, spaced[winner], spaced_values, winner)
                    elif self.error_budget is not None:
                        lower = values[0] - np.array([self.evidence[table.tobytes()]["error_budget"] for table in bank])
                        winner = int(lower.argmax())
                        self.record("error_budget_selector", generator, budget, bank[winner], values, winner)
                else:
                    self.record(generator, "value", budget, bank[nominal_winner], values, nominal_winner)
                if generator in {"model", "pessimistic_fitted_q"}:
                    label = "model" if generator == "model" else "value"
                    unique = {}
                    for index in (0, 7, 31):
                        if not np.array_equal(bank[index], self.baseline):
                            unique.setdefault(bank[index].tobytes(), index)
                    for index in unique.values():
                        self.record("audit", label, budget, bank[index], values, index)

    def diagnostic(self, search=True, fixed=True):
        case, fit = self.case, self.fit
        proposal, advantage = lookahead(fit.nominal, fit.behavior, fit.terminal, case.horizon, case.lookahead)
        bank = candidate_tables(proposal, advantage, fit.behavior, 0.5, case.seed, False)
        if search:
            values = self.score(bank, include_joint=self.error_budget is not None)
            for budget in SEARCH_BUDGETS:
                winner = int(values[0][:budget].argmax())
                self.record("search_control", "model", 0.5, bank[winner], values, winner,
                            search_budget=budget, prefix=case.horizon)
        if fixed:
            prefixes = tuple(depth for depth in (1, 2, 4, 8, 16, 32, 64) if depth <= case.horizon)
            hybrids = np.array([np.concatenate((bank[0, :depth], self.baseline[depth:])) for depth in prefixes])
            hybrid_values = self.score(hybrids, include_joint=self.error_budget is not None)
            for index, depth in enumerate(prefixes):
                self.record("fixed_control", "model", 0.5, hybrids[index], hybrid_values, index,
                            search_budget=1, prefix=depth)
