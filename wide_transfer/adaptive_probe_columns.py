"""Solve the finite protected decision frontier with a small release-mixture program."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp

from wide_transfer.decision_separation import probability_matrix


@dataclass(frozen=True)
class Bound:
    lower: float
    upper: float
    decision_rules: int


class ProtectedHistories:
    """Encode sufficient query counts and their world probabilities."""

    def __init__(self, probes, worlds, budget):
        if type(budget) is not int or budget < 0 or not probes:
            raise ValueError('provide a finite query budget and a nonempty probe menu')
        if any(type(probe.cost) is not int or probe.cost <= 0 or probe.paid_losses for probe in probes):
            raise ValueError('each protected probe needs a known positive cost and no paid losses')
        laws = [probability_matrix(probe.likelihood, worlds) for probe in probes]
        if any(np.any(law <= 0.) for law in laws):
            raise ValueError('the query outcomes must have common full support')
        combined = np.column_stack(laws)
        offsets = np.cumsum([0, *(law.shape[1] for law in laws)])
        spans = tuple(slice(start, stop) for start, stop in zip(offsets[:-1], offsets[1:], strict=True))
        counts = [(0,) * offsets[-1]]
        index = {counts[0]: 0}
        levels = defaultdict(list, {0: [0]})
        children = {}
        for spent in range(budget + 1):
            for state in levels.get(spent, ()):
                arrivals = [-1] * offsets[-1]
                for probe, span in zip(probes, spans, strict=True):
                    if spent + probe.cost > budget:
                        continue
                    count = counts[state]
                    for column in range(span.start, span.stop):
                        after = (*count[:column], count[column] + 1, *count[column + 1:])
                        if after not in index:
                            index[after] = len(counts)
                            counts.append(after)
                            levels[spent + probe.cost].append(index[after])
                        arrivals[column] = index[after]
                children[state] = arrivals

        history = np.asarray(counts) @ np.log(combined).T
        posterior = np.exp(history - logsumexp(history, axis=1, keepdims=True))
        self.density = worlds * posterior
        self.states = tuple(np.asarray(levels[spent]) for spent in sorted(levels))
        self.children = np.asarray([children[state] for state in range(len(counts))])
        self.predictive = posterior @ combined
        self.spans = spans

    def best_rule(self, reward, blocked):
        """Optimize a linear function of the world-specific release probabilities."""
        policies = reward.shape[1]
        terminal = self.density @ reward
        terminal[:, blocked] = -np.inf
        value = np.zeros(len(terminal))
        action = np.zeros(len(terminal), dtype=int)
        for states in reversed(self.states):
            query = []
            for span in self.spans:
                child = self.children[states, span]
                estimate = (value[child] * self.predictive[states, span]).sum(axis=1)
                query.append(np.where(child[:, 0] < 0, -np.inf, estimate))
            options = np.column_stack((terminal[states], *query))
            value[states] = options.max(axis=1)
            action[states] = options.argmax(axis=1)

        reach = np.zeros(len(action))
        reach[0] = 1.
        release = np.zeros_like(reward)
        for states in self.states:
            done = states[action[states] < policies]
            np.add.at(release.T, action[done], reach[done, None] * self.density[done])
            for query, span in enumerate(self.spans):
                chosen = states[action[states] == policies + query]
                children = self.children[chosen, span]
                weights = reach[chosen, None] * self.predictive[chosen, span]
                np.add.at(reach, children.ravel(), weights.ravel())
        if (not np.allclose(release.sum(axis=1), 1., rtol=0., atol=1.e-9)
                or abs(np.sum(reward * release) - value[0]) > 1.e-9):
            raise ValueError('the optimized decision rule did not reproduce its release distribution')
        return float(value[0]), release


def solve(alternatives, probes, budget, risk=.05, *, tolerance=1.e-8):
    """Bracket gain with full-support protected probes and a shared harmless fallback."""
    worlds, policies = alternatives.gain.shape
    fallback = np.all((alternatives.harm == 0.) & (alternatives.gain >= 0.), axis=0)
    if not fallback.any() or not np.isfinite(tolerance) or tolerance <= 0.:
        raise ValueError('provide a shared harmless fallback and positive numerical tolerance')
    rows, limits = alternatives.constraints(risk, conditional=True)
    law = np.arange(len(rows)) % worlds
    target = np.r_[np.zeros(len(rows) - worlds), alternatives.oracle_gain]
    blocked = alternatives.excluded_releases(risk, conditional=True).any(axis=0)
    columns = [rows[:, policy] for policy in np.flatnonzero(~blocked)]
    histories = ProtectedHistories(tuple(probes), worlds, budget)
    upper = 1.
    for _ in range(250):
        count = len(columns)
        result = linprog(np.r_[np.zeros(count), -1.], A_ub=np.column_stack((*columns, target)), b_ub=limits,
                         A_eq=[np.r_[np.ones(count), 0.]], b_eq=[1.], bounds=(0., 1.), method='highs',
                         options={'dual_feasibility_tolerance': 1.e-9, 'primal_feasibility_tolerance': 1.e-9})
        if not result.success:
            raise ValueError(f'the available rule mixtures are infeasible: {result.message}')
        lower = float(result.x[-1])
        if upper - lower <= tolerance:
            return Bound(lower, max(lower, upper), count)
        dual = np.maximum(-result.ineqlin.marginals, 0.)
        by_world = np.zeros((worlds, policies))
        np.add.at(by_world, law, -rows * dual[:, None])
        value, release = histories.best_rule(by_world, blocked)
        if dual @ target > 0.:
            upper = min(upper, float((dual @ limits + value) / (dual @ target)))
        columns.append(np.sum(rows * release[law], axis=1))
    raise ValueError('the protected rule mixture did not reach the requested tolerance')
