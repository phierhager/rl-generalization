"""Test simultaneous randomized context assignments in protected complete episodes."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_development as assess
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.recurrent_option_learning import ANY, GLOBAL_TARGET, RULE_LIMIT, SCREEN_RESETS, checked_reset
from wide_transfer.recurrent_option_learning import control, discover, pressures, propose, screen
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1842110, 1842122)
FITTING_BUDGET = 18_000
ROUNDS = 32
MIN_EFFECT = .004


def factorial(world, reader, reference, capability, options, keys, parent, deadline, floor, score, seed):
    """Estimate each contextual edit under randomized assignments of the other edits."""
    cap = world.interface.horizon + 1
    ordinary = capability.catalogue.ordinary
    rng = Random(f'factorial-option:{seed}')
    rounds = min(ROUNDS, (deadline-reader.spent) // (len(options) * cap))
    if not keys or len(options) < 2 or rounds < 4:
        return (), 'complete'
    estimates = defaultdict(list)
    for block in range(rounds):
        assignment = [rng.sample(options, k=len(options)) for _ in keys]
        for chosen in zip(*assignment, strict=True):
            rules = tuple((key, command) for key, command in zip(keys, chosen, strict=True) if command)
            policy = control(reference, world.interface.horizon, (*rules, *parent), evidence=True)
            _, raw, _, verified = checked_reset(world, reader, policy, ordinary, floor, score)
            if not verified:
                return (), 'mode_mismatch'
            for key, command in zip(keys, chosen, strict=True):
                estimates[key, command, block % 2].append(raw)
    ranked = []
    for key in keys:
        margins = [(min(mean(estimates[key, commands, fold])-mean(estimates[key, (), fold]) for fold in (0, 1)), commands)
                   for commands in options if commands]
        margin, command = max(margins)
        if margin > MIN_EFFECT:
            ranked.append((margin, key, command))
    return tuple((key, command) for _, key, command in sorted(ranked, reverse=True)), 'complete'


def propose_factorial(world, reference, capability, deadline, seed, floor, score):
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    original = checked.spent
    keys, alternatives = discover(world, reference, capability, deadline, floor, score)
    cap = world.interface.horizon + 1
    sequences = tuple((action,) for action in alternatives)
    pairs = tuple((a, b) for a, b in product(alternatives, repeat=2) if a != b)
    global_bank = [(f'global-{index}', ((ANY, sequence),)) for index, sequence in enumerate((*sequences, *pairs))]
    stage_budget = max(0, (deadline - checked.spent) // 3)
    globals_, status = screen(world, checked, reference, capability, global_bank, checked.spent + stage_budget, floor, score)
    log = dict(start=original, global_charge=checked.spent-original, feature_count=len(keys), global_positive=len(globals_))
    if status == 'mode_mismatch' or globals_ and globals_[0][0] >= GLOBAL_TARGET * (1.-floor):
        return globals_, status, dict(log, fit_charge=0, scope_charge=0, rules=0)
    start = checked.spent
    choices = ((), *((action,) for action in capability.allowed_commands if action != world.interface.fallback))
    contexts = tuple(key for key in keys if key[0] == 0)
    parent = globals_[0][2] if globals_ else ()
    reserve = len(pressures(capability)) * SCREEN_RESETS * cap * 3
    fitted, status = factorial(world, checked, reference, capability, choices, contexts, parent,
                               deadline-reserve, floor, score, seed)
    charged = checked.spent
    candidates = [(*fitted[:size], *parent) for size in (len(fitted), RULE_LIMIT, RULE_LIMIT//2) if size and fitted]
    candidates = [(f'factorial-{index}', rules) for index, rules in enumerate(dict.fromkeys(candidates))]
    scopes = ()
    if status == 'complete':
        scopes, status = screen(world, checked, reference, capability, candidates, deadline, floor, score)
    return tuple(sorted((*globals_, *scopes), reverse=True)), status, dict(
        log, fit_charge=charged-start, scope_charge=checked.spent-charged, rules=len(fitted))


def case(identity):
    return [dict(arm=arm, **assess.case(identity, build=build, fit_limit=FITTING_BUDGET))
            for arm, build in (('isolated_contexts', propose), ('simultaneous_contexts', propose_factorial))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=4, type=int)
    args = parser.parse_args()
    roster = [(family, law, draw) for family, spec in assess.design.FAMILIES.items() if spec.qualified
              for law, draw in product(assess.design.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for pair in pool.map(case, roster, chunksize=4) for row in pair]
    write_csv(args.output, rows)
