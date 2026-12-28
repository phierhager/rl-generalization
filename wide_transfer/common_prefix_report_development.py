"""Measure the value of one shared pre-decision report for two fixed policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import terminal_interaction_review_development as review


DRAWS = range(2310570, 2310578)
CALIBRATION, ASSESSMENT, CHECKS = 48, 80, 8
COUNT = CALIBRATION + ASSESSMENT
credit = review.factor.policy.credit


class FirstAnnouncement(credit.Policy):
    def action(self, state, remaining, abort=False):
        return self.fallback if state[1] == 0 else super().action(state, remaining, abort)


def paired_rollouts(panel, family, law, seed, reference, candidate):
    results, costs = [], []
    for label, plan in (('reference', reference), ('candidate', candidate)):
        stream = f'{seed}:{label}'
        logged, charge = credit.protected.probe(panel, family, law, stream, credit.Policy(bank=plan), COUNT)
        costs.append(charge / COUNT)
        early, _ = credit.protected.probe(panel, family, law, stream, FirstAnnouncement(bank=reference), CHECKS)
        for (long_words, long_actions, _), (short_words, short_actions, _) in zip(logged[:CHECKS], early, strict=True):
            length = len(short_actions)
            if (short_actions[-1] != credit.FALLBACK or tuple(short_actions[:-1]) != tuple(long_actions[:length-1])
                    or tuple(short_words[:length]) != tuple(long_words[:length])):
                raise ValueError('the cheap public report must precede the first differing action')
            if credit.step(credit.unwrap(short_words[length-1]), None)[1] != 0:
                raise ValueError('the protected prefix must end at the first public context')
        results.append(credit.programs(logged))
    early, charge = credit.protected.probe(panel, family, law, f'{seed}:short', FirstAnnouncement(bank=reference), COUNT)
    contexts = []
    for words, actions, _ in early:
        profile, step = credit.step(credit.unwrap(words[len(actions)-1]), None)
        if step != 0 or actions[-1] != credit.FALLBACK:
            raise ValueError('short resets must stop at a known context before acting on it')
        contexts.append(profile)
    return results, sum(costs), np.asarray(contexts), charge / COUNT


def series(returns, plan, forecast, floor, span):
    program_columns = {program: index for index, program in enumerate(credit.PROGRAMS)}
    scores = np.asarray([(forecast[profile, program_columns[program]] - floor) / span
                         for profile, program in enumerate(plan)])
    scores = np.clip(scores, 0., 1.)
    average = float(np.mean(scores))
    projected = average + (scores-average) / credit.ScheduledCommitments.slots
    contexts = [visits[0][0] for visits, _ in returns]
    outcomes = np.asarray([(payout-floor) / span for _, payout in returns])
    return outcomes, projected[contexts], projected


def effects(first, second):
    return np.cov(first, second, ddof=1)


def weight(covariance, short_var, relative_cost):
    variance, covariance_value, report_var = covariance[0, 0], covariance[0, 1], covariance[1, 1]
    penalty = sqrt(relative_cost * short_var)
    if report_var <= penalty**2 or abs(covariance_value) <= penalty*sqrt(variance):
        return 0.
    minimum = max(0., variance - covariance_value**2 / report_var)
    reduction = penalty * sqrt(minimum / (report_var * (report_var-penalty**2)))
    slope = np.sign(covariance_value) * (abs(covariance_value)/report_var - reduction)
    return float(np.clip(slope, -2., 2.))


def variance_ratio(direct, report, short_var, relative_cost, scale):
    variance = np.var(direct, ddof=1)
    if variance <= 0.:
        return 1. if scale == 0. else None
    error = direct-scale*report
    upper = sqrt(np.var(error, ddof=1)) + abs(scale)*sqrt(relative_cost*short_var)
    return upper**2 / variance


def estimate(case, panel_ids):
    family, law, draw = case
    panel = import_module(panel_ids[family])
    seed = f'disclosed-shared-public-report-efficiency:{family}:{law}:{draw}'
    reference, candidate, forecast, _, source_cost = review.fit_plan(panel, family, law, seed)
    returns, complete_cost, short_context, shared_cost = paired_rollouts(panel, family, law, seed, reference, candidate)
    floor = panel.FAMILIES[family].baseline
    span = panel.ceiling(family, law) - floor
    old_returns, old_score, old_table = series(returns[0], reference, forecast, floor, span)
    new_returns, new_score, new_table = series(returns[1], candidate, forecast, floor, span)
    direct, report = new_returns-old_returns, new_score-old_score
    first, later = slice(None, CALIBRATION), slice(CALIBRATION, None)
    covariance = effects(direct[first], report[first])
    rows = []
    for shared in (False, True):
        if shared:
            short = (new_table-old_table)[short_context]
            first_var, last_var = (float(np.var(short[subset], ddof=1)) for subset in (first, later))
        else:
            first_var, last_var = (float(np.var(new_table[short_context[subset]], ddof=1)
                                        + np.var(old_table[short_context[subset]], ddof=1)) for subset in (first, later))
        cost = shared_cost * (1. if shared else 2.)
        relative = cost / complete_cost
        scale = weight(covariance, first_var, relative)
        ratios = [variance_ratio(direct[later], report[later], last_var, relative, size) for size in (1., scale)]
        rows.append(dict(family=family, law=law, draw=draw, shared_report=shared, source_charge=source_cost,
                         short_pair_cost=cost, complete_pair_cost=complete_cost, independent_prefix_checks=2*CHECKS,
                         gain=float(np.mean(direct[later])), early_report_contrast=float(np.mean(report[later])),
                         direct_variance=float(np.var(direct[later], ddof=1)), short_variance=last_var,
                         candidate_scale=scale, theoretical_variance_ratio_fixed=ratios[0],
                         theoretical_variance_ratio_selected=ratios[1]))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    factor = review.factor
    cases = (*credit.order.CASES, *factor.earlier.ADDITIONAL_CASES)
    panels = {family: credit.panel.__name__ for family, _ in credit.order.CASES}
    panels.update({family: factor.earlier.additional.__name__ for family, _ in factor.earlier.ADDITIONAL_CASES})
    roster = ((family, law, draw) for (family, law), draw in product(cases, DRAWS[:1] if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(estimate, panel_ids=panels), roster) for row in group])
