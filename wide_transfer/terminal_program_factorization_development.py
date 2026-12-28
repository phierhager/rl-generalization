"""Test return estimates based on randomized program blocks and a declared interaction graph."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import irreversible_directional_bank_development as earlier
from wide_transfer import irreversible_program_bank_development as policy
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.scope_monitor_tasks import SECURE


DRAWS = range(2310000, 2310012)
COUNTS = (32, 96, 256)


class IndependentBlocks(policy.credit.Policy):
    def __init__(self, choices, seed):
        self.options = choices
        super().__init__(seed=seed)

    def advance(self, state, _previous_command, observation):
        profile, _, command = state
        profile, stage = policy.credit.step(policy.credit.unwrap(observation), profile)
        if stage == 0:
            command = self.random.choice(self.options)
        return profile, stage, command


def polynomials(observed, wanted, bank_size):
    weights = bank_size*(observed == wanted)
    effects = weights - 1.
    return weights.prod(axis=1), effects, (effects[:, :-1] * effects[:, 1:]).sum(axis=1)


def errors(records, choices, proposal, reference, forecast, floor, span):
    profiles = np.asarray([[profile for profile, _ in visits] for visits, _ in records], dtype=int)
    lookup = {program: index for index, program in enumerate(choices)}
    played = np.asarray([[lookup[program] for _, program in visits] for visits, _ in records])
    observed = np.asarray([(paid-floor) / span for _, paid in records])
    candidate_total, candidate_local, candidate_pairs = polynomials(played, proposal[profiles], len(choices))
    reference_total, reference_local, reference_pairs = polynomials(played, reference[profiles], len(choices))
    local = candidate_local - reference_local
    pair = candidate_pairs - reference_pairs
    expected = (forecast[profiles].mean(axis=2) - floor) / span
    expected_play = (forecast[profiles, played] - floor) / span
    average = expected.mean(axis=1)
    leaveout = expected_play.mean(axis=1)[:, None] + (expected - expected_play) / played.shape[1]
    combined = .5*observed + .5*(played[:, :-1] == played[:, 1:]).mean(axis=1)
    for law, value, bias_correction in (('independent_payoffs', observed, average),
                                        ('adjacent_agreement', combined, .5*average + .5/len(choices))):
        centered = value - bias_correction
        specific = leaveout if law == 'independent_payoffs' else .5*leaveout + .5/len(choices)
        yield law, dict(whole=(candidate_total-reference_total)*centered,
                        block=local.sum(axis=1)*centered,
                        block_with_control=(local*(value[:, None]-specific)).sum(axis=1),
                        adjacent=(local.sum(axis=1)+pair)*centered), candidate_total, reference_total


def assess(case, panels):
    family, law, draw = case
    credit = policy.credit
    panel, seed = import_module(panels[family]), f'engineering-terminal-program-factorization:{family}:{law}:{draw}'
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    scout = credit.Policy(seed=f'{seed}:fitting-choice', shared=True)
    source, initial_charge = credit.protected.probe(panel, family, law, f'{seed}:fitting', scout, policy.SOURCE)
    fitted = policy.forecast(credit.programs(source))
    nominees = policy.choose_bank(fitted)
    bank = tuple(credit.PROGRAMS[index] for index in nominees)
    forecast = fitted[:, nominees]
    selected, reference = forecast.argmax(axis=1), np.zeros(credit.PROFILES, dtype=int)
    logger = IndependentBlocks(bank, f'{seed}:logged-randomization')
    paths, charge = credit.protected.probe(panel, family, law, f'{seed}:logging', logger, COUNTS[-1])
    logging = credit.programs(paths)
    charges = [len(actions) + 1 for _, actions, _ in paths]
    if sum(charges) != charge:
        raise ValueError('the complete logging sample must account for every interaction')
    physical = tuple(credit.COMMANDS.index(DRIVE[command == SECURE]) if law == 'actions' and command in DRIVE else index
                     for index, command in enumerate(credit.COMMANDS))
    implemented = [tuple(physical[index] for index in program) for program in bank]
    task = panel.TASKS[family]
    scores = np.asarray([[task.payouts(profile, law)[program] for program in implemented]
                         for profile in range(credit.PROFILES)])
    latent_grade = (.984 + 1.) / 2
    delta = latent_grade * np.mean(scores[np.arange(len(selected)), selected] - scores[:, 0])
    agreement = np.square(np.bincount(selected, minlength=len(bank)) / len(selected)).sum() - 1.
    truth = dict(independent_payoffs=delta, adjacent_agreement=.5*(delta+agreement))
    rows = []
    for measurement, estimators, selected_weight, baseline_weight in errors(logging, bank, selected, reference, forecast, floor, span):
        for count in COUNTS:
            for label, scores in estimators.items():
                estimate = float(scores[:count].mean())
                rows.append(dict(family=family, law=law, draw=draw, dependence=measurement, estimator=label, logs=count,
                                 fitting_charge=initial_charge, logging_charge=sum(charges[:count]),
                                 switched_profiles=int(np.count_nonzero(selected)), oracle=truth[measurement],
                                 estimate=estimate, full_candidate_matches=int(np.count_nonzero(selected_weight[:count])),
                                 full_reference_matches=int(np.count_nonzero(baseline_weight[:count]))))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cases = (*policy.credit.order.CASES, *earlier.ADDITIONAL_CASES)
    panels = {family: policy.credit.panel.__name__ for family, _ in policy.credit.order.CASES}
    panels.update({family: earlier.additional.__name__ for family, _ in earlier.ADDITIONAL_CASES})
    roster = ((family, law, draw) for (family, law), draw in product(cases, DRAWS[:1] if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(assess, panels=panels), roster) for row in group])
