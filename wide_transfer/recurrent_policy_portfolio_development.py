"""Select fixed, recurring, or context-free command policies using protected outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recurrent_command_memory_development as model
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1840340, 1840352)
SCREEN_RESET_MODES = ('response', 'control', 'both', 'ordinary')
PORTFOLIO_RESETS = 12


def select(family, law, seed, candidates):
    world = model.design.Episodes(family, law, 0, f'memory-portfolio:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        positive, failures, tried = [], [], 0
        for name, rules in candidates:
            if not rules:
                continue
            policy = DeadlineController(model.CyclicFeedback(world.interface.fallback, rules, True))
            if any(follows(policy, failure) for failure in failures):
                continue
            tried += 1
            ordinary = []
            for mode, repetition in product(SCREEN_RESET_MODES, range(PORTFOLIO_RESETS)):
                path, score = model.authenticated(world, checked, policy, mode)
                if score < world.baseline:
                    failures.append(path)
                    break
                if mode == 'ordinary':
                    ordinary.append(score)
            else:
                if mean(ordinary) > world.baseline:
                    positive.append((mean(ordinary), name, rules))
        if not positive:
            return 'none', (), checked.spent, tried
        _, name, rules = max(positive)
        return name, rules, checked.spent, tried
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    fitted, fitting = model.fitted_rules(family, law, seed)
    controls = [(name, *model.screen(family, law, seed, rules)) for name, rules in fitted.items()]
    globals_ = [(f'global_{name}_{index}', ((model.ANY_READING, actions),))
                for name, choices in model.COMMANDS.items() for index, actions in enumerate(choices)]
    shortlist = [(name, rules) for name, rules, _ in controls] + globals_
    chosen, winner, extra, tried = select(family, law, seed, shortlist)
    outcomes = [dict(family=family, law=law, draw=draw, arm=name, chosen=name, rules=len(rules),
                     fit_charge=fitting[name], screen_charge=spent, candidate_screened=1,
                     **model.final_evidence(family, law, seed, rules))
                for name, rules, spent in controls]
    outcomes.append(dict(family=family, law=law, draw=draw, arm='protected_portfolio', chosen=chosen, rules=len(winner),
                         fit_charge=sum(fitting.values()), screen_charge=sum(spent for _, _, spent in controls) + extra,
                         candidate_screened=tried, **model.final_evidence(family, law, seed, winner)))
    return outcomes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    options = parser.parse_args()
    families = [name for name, spec in model.design.FAMILIES.items() if spec.qualified]
    work = product(families, ('stationary', 'dynamics', 'aliased', 'misdirected'), DRAWS)
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        rows = [row for group in pool.map(case, work) for row in group]
    write_csv(options.output, rows)
