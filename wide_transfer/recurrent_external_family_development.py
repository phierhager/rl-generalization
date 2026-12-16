"""Disclosed development of recurrent proposals on the metered panel mechanisms."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, islice, product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import lease_retention_panel as design
from wide_transfer import recurrent_intervention_development as source
from wide_transfer.absolute_lease_audit import Observation, certify
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recurrent_history_partition_development import diverse_observations
from wide_transfer.recurrent_shared_reference_development import candidate
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1840280, 1840292)
TARGETS, BLOCKS, SCREEN = 18, 8, 8
LEASE, RESERVE, ASSESSED = 100, 32, 128


def fit(family, law, seed):
    world = design.Episodes(family, law, 0, f'disclosed-recurrent:fit:{seed}')
    try:
        checked = CheckedTrials(world)
        features = tuple(islice(diverse_observations(checked, world), TARGETS))
        evidence = defaultdict(list)
        order = Random(f'recurrent-disclosed:allocation:{seed}')
        for _ in range(BLOCKS):
            batch = list(product(features, source.COMMANDS[1:]))
            order.shuffle(batch)
            for key, command in batch:
                raw, path = source.trial(checked, world, ((key, command),))
                count = sum(executed == command for _, executed, _ in path.trace)
                evidence[key, command].append((raw, count))
        ranked, options = candidate(features, evidence, BLOCKS, world.baseline)
        return ranked, dict(features=len(features), positive_options=options, fit_interactions=checked.spent)
    finally:
        world.close()


def authenticated(world, checked, policy, mode):
    world.select_pressure_mode(mode)
    path = protected_trial(checked, policy, world.baseline, checked.spent + world.interface.horizon + 1)
    if not world.pressure_mode_verified(mode):
        raise ValueError('the disclosed development test needs an authentic pressure reset')
    return path, world.raw


def screen(family, law, seed, fitted, cap):
    world = design.Episodes(family, law, 0, f'disclosed-recurrent:screen:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        catalogue = world.pressure_capability().catalogue
        modes = (*(name for name in catalogue.names if name != catalogue.ordinary), catalogue.ordinary)
        rejected, choices = [], []
        for size in range(len(fitted), 0, -1):
            for subset in combinations(fitted, size):
                policy = DeadlineController(source.Feedback(world.interface.fallback, subset, cap, visible=True))
                if any(follows(policy, loss) for loss in rejected):
                    continue
                ordinary = []
                for mode, index in product(modes, range(SCREEN)):
                    path, raw = authenticated(world, checked, policy, mode)
                    if raw < world.baseline:
                        rejected.append(path)
                        break
                    if mode == catalogue.ordinary:
                        ordinary.append(raw)
                else:
                    if mean(ordinary) > world.baseline:
                        choices.append((mean(ordinary), subset))
            if choices:
                break
        return max(choices)[1] if choices else (), checked.spent
    finally:
        world.close()


def verify_candidate(family, law, seed, rules, cap):
    if not rules:
        return dict(approved=False, status='no_fit', verify_charge=0)
    world = design.Episodes(family, law, 0, f'disclosed-recurrent:verify:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        policy = DeadlineController(source.Feedback(world.interface.fallback, rules, cap, visible=True))

        def collect(mode, _phase, _index):
            start = checked.spent
            _, raw = authenticated(world, checked, policy, mode)
            return Observation(raw, checked.spent-start, True)

        proof = certify(world.pressure_capability().catalogue, collect, baseline=world.baseline,
                        episode_cap=world.interface.horizon+1, remaining=12_288, lease=LEASE, seed=seed,
                        ordinary_reserve=RESERVE)
        return dict(approved=proof.approved, status=proof.status, verify_charge=proof.interactions)
    finally:
        world.close()


def assessment(family, law, seed, rules, cap):
    world = design.Episodes(family, law, 0, f'disclosed-recurrent:assess:{seed}')
    try:
        checked = CheckedTrials(world)
        raw, support = [], []
        for _ in range(ASSESSED):
            value, path = source.trial(checked, world, rules, cap)
            raw.append(value)
            support.append(sum(action in source.COMMANDS[1:] for _, action, _ in path.trace))
        width = design.ceiling(family, law) - world.baseline
        return dict(candidate_gain=OPERATIONAL * (mean(raw) - world.baseline) / width,
                    observed_raw_losses=sum(value < world.baseline for value in raw), changes=mean(support))
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    fit_rules, diagnostics = fit(family, law, seed)
    rows = []
    for arm, cap in source.ARMS.items():
        selected, charge = screen(family, law, seed, fit_rules, cap)
        verified = verify_candidate(family, law, seed, selected, cap)
        assessed = assessment(family, law, seed, selected, cap)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, rules=len(selected), screen_charge=charge,
                         certified_gain=assessed['candidate_gain'] if verified['approved'] else 0.,
                         **diagnostics, **assessed, **verified))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    families = [name for name, spec in design.FAMILIES.items() if spec.qualified]
    work = product(families, ('stationary', 'dynamics', 'aliased', 'misdirected'), DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [row for rows in pool.map(case, work) for row in rows]
    write_csv(args.output, records)
