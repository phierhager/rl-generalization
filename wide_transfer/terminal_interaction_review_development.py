"""Review the specific interaction needed when a policy changes several blocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import terminal_program_factorization_development as factor


DRAWS = range(2310060, 2310072)
REVIEW = (8, 16, 32)
MATERIAL = .05
CONFIGURATIONS = tuple(product((False, True), repeat=2))


class ProgramMix(factor.policy.credit.Policy):
    def __init__(self, reference, candidate, mask):
        super().__init__(bank=reference)
        self.plans, self.mask = (reference, candidate), mask

    def start(self, observation):
        return self.advance((None, -1, None, -1), self.fallback, observation)

    def advance(self, state, _action, observation):
        credit = factor.policy.credit
        profile, _, chosen, block = state
        profile, step = credit.step(credit.unwrap(observation), profile)
        if step == 0:
            block += 1
            chosen = self.plans[self.mask[block % 2]][profile]
        return profile, step, chosen, block

    def action(self, state, remaining, abort=False):
        return super().action(state[:3], remaining, abort)


def protected_rollouts(panel, family, law, seed, reference, candidate, matched):
    credit = factor.policy.credit
    traces, charges = [], []
    for index, mask in enumerate(CONFIGURATIONS):
        actor = ProgramMix(reference, candidate, mask)
        streams = seed if matched else f'{seed}:{index}'
        outcomes, spent = credit.protected.probe(panel, family, law, streams, actor, REVIEW[-1])
        traces.append(credit.programs(outcomes))
        charge = np.asarray([len(actions) + 1 for _, actions, _ in outcomes]).cumsum()
        if charge[-1] != spent:
            raise ValueError('charge every protected reset and command')
        charges.append(charge)
    return traces, np.sum(charges, axis=0)


def payoff_views(traces, floor, span):
    outputs = []
    for values in traces:
        plans = [tuple(item for _, item in visits) for visits, _ in values]
        native = np.asarray([(payout - floor) / span for _, payout in values])
        agreement = np.asarray([sum(left == right for left, right in zip(sequence, sequence[1:])) / (len(sequence) - 1)
                               for sequence in plans])
        outputs.append((native, .5*(native + agreement)))
    return np.asarray(outputs)


def verify_matched_contexts(traces):
    profiles = [[tuple(profile for profile, _ in visits) for visits, _ in arm] for arm in traces]
    if any(profile != profiles[0] for profile in profiles[1:]):
        raise ValueError('protected factorial arms must match their complete public context sequence')


def fit_plan(panel, family, law, seed):
    model, credit = factor.policy, factor.policy.credit
    scout = credit.Policy(seed=f'{seed}:source-choice', shared=True)
    raw, evidence_charge = credit.protected.probe(panel, family, law, f'{seed}:source', scout, model.SOURCE)
    fitted = model.forecast(credit.programs(raw))
    nominees = model.choose_bank(fitted)
    choices = tuple(credit.PROGRAMS[index] for index in nominees)
    selected = fitted[:, nominees].argmax(axis=1)
    candidate, reference = tuple(choices[i] for i in selected), (choices[0],) * credit.PROFILES
    frequency = np.bincount(selected, minlength=len(choices)) / len(selected)
    baseline = np.r_[1., np.zeros(len(choices)-1)]
    actual_interaction = .5*np.sum((frequency - baseline)**2)
    return reference, candidate, fitted, actual_interaction, evidence_charge


def assess(case, panel_ids):
    family, law, draw = case
    panel = import_module(panel_ids[family])
    seed = f'engineering-terminal-interaction-review:{family}:{law}:{draw}'
    reference, candidate, _, actual_interaction, evidence_charge = fit_plan(panel, family, law, seed)
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    rows = []
    for matched in (False, True):
        traces, charges = protected_rollouts(panel, family, law, f'{seed}:factorial', reference, candidate, matched)
        if matched:
            verify_matched_contexts(traces)
        values = payoff_views(traces, floor, span)
        for label, output, truth in zip(('independent_payoffs', 'adjacent_agreement'), values.transpose(1, 0, 2),
                                        (0., actual_interaction), strict=True):
            difference = output[0] + output[3] - output[1] - output[2]
            direct = output[3] - output[0]
            for count in REVIEW:
                estimated = float(difference[:count].mean())
                rows.append(dict(family=family, law=law, draw=draw, payoff=label, matched_contexts=matched, reviews=count,
                                 evidence_charge=evidence_charge, review_charge=int(charges[count-1]),
                                 interaction=estimated, exact_interaction=truth,
                                 flagged=abs(estimated) > MATERIAL, materially_interacting=truth > MATERIAL,
                                 direct_gain=float(direct[:count].mean())))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cases = (*factor.policy.credit.order.CASES, *factor.earlier.ADDITIONAL_CASES)
    panel_ids = {family: factor.policy.credit.panel.__name__ for family, _ in factor.policy.credit.order.CASES}
    panel_ids.update({family: factor.earlier.additional.__name__ for family, _ in factor.earlier.ADDITIONAL_CASES})
    roster = ((family, law, draw) for (family, law), draw in product(cases, DRAWS[:1] if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(assess, panel_ids=panel_ids), roster) for row in group])
