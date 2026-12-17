"""Reduce protected interaction-test variance when contexts cannot be matched."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import terminal_interaction_review_development as review


DRAWS = range(2310120, 2310132)


def contrast(arms):
    return arms[0] + arms[3] - arms[1] - arms[2]


def audit(case, panels):
    family, law, draw = case
    panel = import_module(panels[family])
    seed = f'engineering-terminal-interaction-adjustment:{family}:{law}:{draw}'
    reference, candidate, forecast, true_interaction, source = review.fit_plan(panel, family, law, seed)
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    program_columns = {program: index for index, program in enumerate(review.factor.policy.credit.PROGRAMS)}
    rows = []
    for matched in (False, True):
        results, charges = review.protected_rollouts(panel, family, law, f'{seed}:review', reference, candidate, matched)
        prognosis = np.asarray([[(mean(forecast[profile, program_columns[program]] for profile, program in visits) - floor)/span
                                 for visits, _ in arm] for arm in results])
        control = contrast(prognosis)
        if matched:
            review.verify_matched_contexts(results)
            if not np.allclose(control, 0., atol=1e-12):
                raise ValueError('the frozen additive prognosis must cancel on exact matched contexts')
        payoffs = review.payoff_views(results, floor, span)
        for index, (law_name, truth) in enumerate((('independent_payoffs', 0.), ('adjacent_agreement', true_interaction))):
            scores = contrast(payoffs[:, index])
            for level in (0., .5, 1.):
                benefits = scores - level*control
                for count in review.REVIEW:
                    estimate = float(benefits[:count].mean())
                    rows.append(dict(family=family, law=law, draw=draw, payoff=law_name, matched_contexts=matched,
                                     strength=level, resets=count, scout_charge=source, review_charge=int(charges[count-1]),
                                     truth=truth, estimate=estimate, flagged=bool(abs(estimate) > review.MATERIAL),
                                     material=bool(truth > review.MATERIAL)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    factor = review.factor
    cases = (*factor.policy.credit.order.CASES, *factor.earlier.ADDITIONAL_CASES)
    panels = {family: factor.policy.credit.panel.__name__ for family, _ in factor.policy.credit.order.CASES}
    panels.update({family: factor.earlier.additional.__name__ for family, _ in factor.earlier.ADDITIONAL_CASES})
    roster = ((family, law, draw) for (family, law), draw in product(cases, DRAWS[:1] if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(audit, panels=panels), roster) for row in group])
