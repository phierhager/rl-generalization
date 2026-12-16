"""Compare a fixed lease with one sized to the remaining interaction budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import read_json, write_csv
from wide_transfer import repeat_assurance_panel as tasks
from wide_transfer.absolute_lease_audit import longest_feasible_lease
from wide_transfer.context_repair import controller
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import tuples
from wide_transfer.long_lease_retention_development import check, make_catalogue
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.positive_retention_development import ProtectedActionFilter, sample
from wide_transfer.repeat_assurance_repair import ARMS
from wide_transfer.repeat_assurance_test_power import PANEL_LAWS
from wide_transfer.transport_learner import CheckedTrials


OFFSET, SHARDS, GAIN_RESERVE = 30, 8, 24
POLICIES = ('fixed_100', 'metered')


def deliver(family, law, seed, policy, ceiling, requested, slots):
    world = tasks.Episodes(family, law, 0, f'metered-retention-assess:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        surplus, loss, served = 0., False, 0
        for _ in range(requested):
            raw = sample(world, checked, policy, None)
            served += 1
            surplus += raw - world.baseline
            if raw < world.baseline:
                loss = True
                break
        width = ceiling - world.baseline
        gain = OPERATIONAL * surplus / (width * slots)
        return served, gain, loss
    finally:
        world.close()


def evaluate(row):
    family, law, draw = (row[k] for k in ('family', 'regime', 'draw'))
    review = row['arms'][ARMS[-1]]['review']
    if not review or not row['switch'] <= review['start'] <= row['clocks'][-1]:
        return []
    seed = f'metered-retention:{family}:{law}:{draw}'
    ticket, budget = tuples(review['original']), TOTAL - review['start']
    assessments, results = {}, []
    for variant in POLICIES:
        world = tasks.Episodes(family, law, 0, f'metered-retention-probe:{seed}')
        try:
            horizon = world.interface.horizon
            cap = horizon + 1
            candidate = ProtectedActionFilter(controller(DeadlineController(tasks.reference(world)), ticket, horizon))
            lease = 100
            if variant == 'metered':
                catalogue, _ = make_catalogue(world, 'isolated')
                plan = longest_feasible_lease(catalogue, remaining=budget, episode_cap=cap,
                                              max_lease=380, ordinary_reserve=GAIN_RESERVE)
                lease = plan.service_episodes if plan else 0
            reserved = budget - 2 * cap * lease
            proof = (check(world, candidate, seed, 'isolated', lease, reserved, ordinary_reserve=GAIN_RESERVE)
                     if lease and reserved >= 0 else None)
        finally:
            world.close()
        if proof and proof.approved and lease not in assessments:
            assessments[lease] = deliver(family, law, seed, candidate, row['ceiling'], lease, budget // (2 * cap))
        served, gain, loss = assessments[lease] if proof and proof.approved else (0, 0., False)
        results.append(dict(family=family, law=law, draw=draw, rule=variant,
                            planned_service=lease, metered_interactions=budget, audit_allowance=max(0, reserved),
                            proof_status=proof.status if proof else 'budget', pressure=0 if proof is None else len(proof.pressure),
                            ordinary=0 if proof is None else len(proof.ordinary),
                            proof_interactions=0 if proof is None else proof.interactions,
                            served=served, offered_oracle_share_per_slot=gain, any_service_raw_loss=loss))
    return results


def examine(job):
    family, shard, _ = job
    target = tasks.DRAWS[OFFSET * tasks.SHARDS[family] + shard]
    return [item for row in registered_cases(tasks, ARMS, *job)
            if row['regime'] in PANEL_LAWS and row['draw'] == target for item in evaluate(row)]


def report(cache, output, workers):
    recorded = read_json(cache)
    jobs = [(family, shard, recorded[f'repeat-assurance-shard-{family}-{shard}'])
            for family, task in tasks.FAMILIES.items() if task.qualified for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = [row for batch in executor.map(examine, jobs, chunksize=1) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=2)
    report(**vars(parser.parse_args()))
