"""Pair complete protected returns by a shared public opening, using independent resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from math import log
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from confirmatory.study import write_csv
from online_study.learning import BET_FRACTIONS
from wide_transfer import separated_prefix_forecast_development as prefix


DRAWS = range(2310600, 2310612)
GROUPS = (1, 2, 4)
BUDGETS = (8192, 16384, 32768)
PAIRS, VARIANCE_PAIRS, ALPHA = 128, 64, .05
early, credit = prefix.early, prefix.early.credit
trial_tools = credit.protected.model.previous.live.live


def opening(words):
    for index, word in enumerate(words):
        context, stage = credit.step(credit.unwrap(word), None)
        if stage == 0:
            return index, context
    raise ValueError('each reset must reach its first public opening')


def strata(forecast, groups):
    order = np.argsort(forecast, kind='stable')
    membership = np.empty(len(order), dtype=int)
    for label, contexts in enumerate(np.array_split(order, groups)):
        membership[contexts] = label
    return membership


class OpeningFilter(credit.Policy):
    """Request retreat before the first commitment if the reset's group differs."""

    def __init__(self, reference, membership):
        super().__init__(bank=reference)
        self.membership = membership
        self.target = None

    def start(self, reading):
        state = super().advance((None, -1, None), self.fallback, reading)
        return state, self.acceptance(state, None)

    def advance(self, state, previous, reading):
        base, accepted = state
        state = super().advance(base, previous, reading)
        return state, self.acceptance(state, accepted)

    def acceptance(self, state, accepted):
        context, stage, _ = state
        if accepted is None and stage == 0:
            return self.membership[context] == self.target
        return accepted

    def action(self, state, remaining, abort=False):
        base, accepted = state
        return super().action(base, remaining, abort or (accepted is not None and not accepted))


def complete(panel, family, law, seed, plan, count):
    rows, charge = credit.protected.probe(panel, family, law, seed, credit.Policy(bank=plan), count)
    contexts = np.array([opening(words)[1] for words, _, _ in rows])
    values = np.array([value for _, _, value in rows])
    sizes = np.array([len(commands)+1 for _, commands, _ in rows])
    if sizes.sum() != charge or np.any((values < 0.) | (values > 1.)):
        raise ValueError('complete neutral resets require bounded and fully metered returns')
    return rows, contexts, values, sizes


def matched_reference(panel, family, law, seed, reference, membership, targets):
    actor = OpeningFilter(reference, membership)
    controller = trial_tools.DeadlineController(actor)
    attempts = 2 * (int(membership.max())+1) * len(targets)

    def collect(trials, _capability):
        values, costs = [], []
        spent, rejected = 0, 0
        for _ in range(attempts):
            actor.target = targets[len(values)] if len(values) < len(targets) else -1
            result = trials.gather(controller, 1, 'opening_matched_reference')
            if len(result) != 1:
                raise ValueError('missing authenticated reference reset')
            (words, commands, raw), = trial_tools.histories(result)
            first, context = opening(words)
            spent += len(commands)+1
            if not 0. <= raw <= 1.:
                raise ValueError('reference returns must be bounded')
            if membership[context] == actor.target:
                if commands[first] == credit.FALLBACK:
                    raise ValueError('matched protected openings must reach commitment')
                values.append(raw)
                costs.append(spent)
            elif first+1 != len(commands) or commands[first] != credit.FALLBACK:
                raise ValueError('rejected openings must retreat before commitment')
            else:
                rejected += bool(len(values) < len(targets))
        return np.asarray(values), np.asarray(costs), rejected, spent

    (reference_values, costs, rejected, spent), charge = credit.protected.protected(
        panel, family, law, seed, attempts, collect)
    if spent != charge:
        raise ValueError('include each reset and each abandoned reference prefix in the ledger')
    return reference_values, costs, rejected


def outcomes(common, differences, costs, pilot_delay, *, groups, reuse_pilot, rejected):
    running = np.log1p(differences[:, None] * BET_FRACTIONS).cumsum(axis=0)
    wealth = logsumexp(running, axis=1) - log(len(BET_FRACTIONS))
    crossing = np.flatnonzero(wealth >= -log(ALPHA))
    hit = None if not len(crossing) else int(costs[crossing[0]] + pilot_delay)
    if len(differences) < VARIANCE_PAIRS:
        raise ValueError('the independent variance readout needs all of its fixed pairs')
    fixed = differences[:VARIANCE_PAIRS]
    row = dict(common, groups=groups, reuse_pilot=reuse_pilot, rejection_attempts=rejected,
               complete_pairs=len(differences), first_gain_hit=hit, variance_pairs=len(fixed),
               mean_gain=float(np.mean(fixed)), variance=float(np.var(fixed, ddof=1)),
               pair_cost=float(costs[len(fixed)-1]/len(fixed)))
    paid = costs + pilot_delay
    for budget in BUDGETS:
        deadline = common['pilot_charge'] + budget
        row[f'pairs_at_{budget}'] = int(np.searchsorted(paid, deadline, side='right'))
        row[f'gain_crossing_at_{budget}'] = hit is not None and hit <= deadline
    return row


def compare(case, panels):
    family, law, draw = case
    panel = import_module(panels[family])
    seed = f'disclosed-independent-opening-matching:{family}:{law}:{draw}'
    reference, candidate, forecast, _, source_charge = early.review.fit_plan(panel, family, law, seed)
    pilots = [complete(panel, family, law, f'{seed}:pilot:{label}', plan, early.CALIBRATION)
              for label, plan in (('reference', reference), ('candidate', candidate))]
    floor = panel.FAMILIES[family].baseline
    span = panel.ceiling(family, law) - floor
    estimates = []
    for (histories, contexts, _, _), plan in zip(pilots, (reference, candidate), strict=True):
        returns, _, prior = early.series(credit.programs(histories), plan, forecast, floor, span)
        estimates.append(prefix.calibrated_score(returns, contexts, prior))
    pooled = np.mean(estimates, axis=0)
    pilot_charge = sum(int(pilot[-1].sum()) for pilot in pilots)
    outputs = []
    for null, plan in ((False, candidate), (True, reference)):
        common = dict(family=family, law=law, draw=draw, null=null, source_charge=source_charge,
                      pilot_charge=pilot_charge)
        _, contexts, new, new_costs = complete(panel, family, law, f'{seed}:candidate:{null}', plan, PAIRS)
        for groups in GROUPS:
            membership = strata(pooled, groups)
            old, reference_cost, rejected = matched_reference(
                panel, family, law, f'{seed}:compare:{null}', reference, membership, membership[contexts])
            pair_cost = new_costs.cumsum()[:len(old)] + reference_cost
            differences = new[:len(old)] - old
            outputs.append(outcomes(common, differences, pair_cost, pilot_charge, groups=groups,
                                    reuse_pilot=False, rejected=rejected))
            if groups == 1:
                _, _, pilot_old, pilot_old_cost = pilots[0]
                second = (complete(panel, family, law, f'{seed}:pilot:null', reference, early.CALIBRATION)
                          if null else pilots[1])
                actual_pilot = (pilot_old_cost + second[-1]).cumsum()
                if actual_pilot[-1] != pilot_charge:
                    raise ValueError('the two versions of the pilot must have the same full interaction charge')
                all_costs = np.concatenate((actual_pilot, pilot_charge+pair_cost))
                all_returns = np.concatenate((second[2]-pilot_old, differences))
                outputs.append(outcomes(common, all_returns, all_costs, 0, groups=groups,
                                        reuse_pilot=True, rejected=0))
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    factor = early.review.factor
    cases = (*credit.order.CASES, *factor.earlier.ADDITIONAL_CASES)
    panels = {family: credit.panel.__name__ for family, _ in credit.order.CASES}
    panels.update({family: factor.earlier.additional.__name__ for family, _ in factor.earlier.ADDITIONAL_CASES})
    roster = ((family, law, draw) for (family, law), draw in product(cases, DRAWS[:1] if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(compare, panels=panels), roster) for row in group])
