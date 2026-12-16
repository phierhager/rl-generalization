"""Check long-lease evidence and violated reset contracts on disclosed mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import read_json, write_csv
from wide_transfer import repeat_assurance_panel as tasks
from wide_transfer.absolute_lease_audit import Observation, ProtectedModes, certify
from wide_transfer.context_repair import controller
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.positive_retention_development import ProtectedActionFilter, grid, sample
from wide_transfer.repeat_assurance_repair import ARMS
from wide_transfer.repeat_assurance_test_power import PANEL_LAWS
from wide_transfer.transport_learner import CheckedTrials


OFFSET, SHARDS = 29, 8
LENGTHS = (100, 380)
MENUS = ('registered', 'isolated', 'misdelivered')


def make_catalogue(world, menu):
    selections, mixtures = grid(world, 'registered' if menu == 'registered' else 'isolated')
    names = tuple(f'mode_{index}' for index in range(len(selections)))
    modes = dict(zip(names, selections, strict=True))
    catalogue = ProtectedModes(names[0], names, tuple(mixtures), (0., 1., 1., 1.))
    return catalogue, modes


def check(world, candidate, seed, menu, lease, budget, *, ordinary_reserve=None):
    catalogue, modes = make_catalogue(world, menu)
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))

    def collect(name, phase, index):
        selected = modes[name]
        world.task.resets.seed(f'{seed}:{lease}:{phase}:{index}')
        actual = selected[::-1] if menu == 'misdelivered' and isinstance(selected, tuple) else selected
        start = checked.spent
        raw = sample(world, checked, candidate, actual)
        valid = not isinstance(selected, tuple) or (world.task.control_pressure, world.task.repair_pressure) == selected
        return Observation(raw, checked.spent - start, valid)

    return certify(catalogue, collect, baseline=world.baseline, episode_cap=world.interface.horizon + 1,
                   remaining=budget, lease=lease, seed=seed, ordinary_reserve=ordinary_reserve)


def assess(family, law, seed, policy, ceiling, lease):
    world = tasks.Episodes(family, law, 0, f'long-retention-service:{seed}:{lease}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        returns = [sample(world, checked, policy, None) for _ in range(lease)]
        return (OPERATIONAL * (mean(returns) - world.baseline) / (ceiling - world.baseline),
                min(returns) < world.baseline)
    finally:
        world.close()


def evaluate(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    review = row['arms'][ARMS[-1]]['review']
    if not review or not row['switch'] <= review['start'] <= row['clocks'][-1]:
        return []
    ticket = tuples(review['original'])
    budget = TOTAL - review['start']
    label = f'long-lease-retention:{family}:{law}:{draw}'
    results = []
    assessments = {}
    for lease, menu in product(LENGTHS, MENUS):
        world = tasks.Episodes(family, law, 0, f'long-retention-fit:{label}:{lease}')
        try:
            policy = ProtectedActionFilter(controller(DeadlineController(tasks.reference(world)), ticket, world.interface.horizon))
            proof = check(world, policy, label, menu, lease, budget)
        finally:
            world.close()
        if proof.approved and lease not in assessments:
            assessments[lease] = assess(family, law, label, policy, row['ceiling'], lease)
        gain, loss = assessments[lease] if proof.approved else (0., False)
        results.append(dict(family=family, law=law, draw=draw, lease=lease, menu=menu,
                            proof_status=proof.status, required_pressure=proof.required_pressure_resets,
                            observed_pressure=len(proof.pressure), observed_ordinary=len(proof.ordinary),
                            charge=proof.interactions, meter=budget, gain_lower=proof.gain_lower,
                            offered_oracle_share=gain, any_service_raw_loss=loss))
    return results


def examine(work):
    family, shard, _signature = work
    target = tasks.DRAWS[OFFSET * tasks.SHARDS[family] + shard]
    return [value for row in registered_cases(tasks, ARMS, *work)
            if row['regime'] in PANEL_LAWS and row['draw'] == target for value in evaluate(row)]


def report(cache, output, workers):
    sources = read_json(cache)
    jobs = [(family, index, sources[f'repeat-assurance-shard-{family}-{index}'])
            for family, spec in tasks.FAMILIES.items() if spec.qualified for index in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [item for batch in pool.map(examine, jobs, chunksize=1) for item in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
