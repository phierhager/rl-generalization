"""Test absolute retention of fixed repeated policies on disclosed pressure laws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import expm1, log1p
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import read_json, write_csv
from online_split_audit import lower_mean
from wide_transfer import repeat_assurance_panel as tasks
from wide_transfer.challenge_lease_bound import design
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.context_repair import controller
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.repeat_assurance_repair import ARMS
from wide_transfer.repeat_assurance_test_power import ISOLATED, PANEL_LAWS, SAFETY, TAIL, weights
from wide_transfer.scope_monitor_tasks import FAST, KEEP
from wide_transfer.transport_learner import CheckedTrials


OFFSET, SHARDS = 27, 10
LEASE, GAIN_RESETS, MAX_PRESSURE_TRIALS = 100, 96, 384
MENUS = ('registered', 'isolated')


class ProtectedActionFilter:
    """Apply the evaluator's verified nonpressure action restriction."""

    def __init__(self, candidate):
        self.candidate = candidate
        self.representation, self.fallback = candidate.representation, candidate.fallback
        self.guards, self.table = candidate.guards, candidate.table

    def action(self, state, remaining, abort=False):
        action = self.candidate.action(state, remaining, abort)
        return KEEP if action == FAST else action


def grid(world, menu):
    if menu == 'registered':
        modes, mixtures = tuple(world.assay_modes), []
        for mode in modes:
            world.set_assay_mode(mode)
            mixtures.append(weights(world.pressure_rates()))
        world.set_assay_mode(None)
        return modes, mixtures
    modes = (None, (False, True), (True, False), (True, True))
    return modes, (weights(world.pressure_rates()), *ISOLATED)


def sample(world, checked, policy, mode):
    world.forced = mode if isinstance(mode, tuple) else None
    world.set_assay_mode(None if isinstance(mode, tuple) else mode)
    trial = protected_trial(checked, policy, world.baseline, checked.spent + world.interface.horizon + 1)
    if world.blocked or any(action == FAST for _, action, _ in trial.trace):
        raise ValueError('the protected action contract failed')
    if world.forced is not None and (world.task.control_pressure, world.task.repair_pressure) != world.forced:
        raise ValueError('the protected reset failed its independently checked pressure assignment')
    return world.raw


def attempt(world, ticket, meter, seed, menu):
    horizon, baseline = world.interface.horizon, world.baseline
    policy = ProtectedActionFilter(controller(DeadlineController(tasks.reference(world)), ticket, horizon))
    modes, mixtures = grid(world, menu)
    raw_cap = -expm1(log1p(-SAFETY / OPERATIONAL) / LEASE)
    layout = design(mixtures[0], mixtures, raw_cap, tail=TAIL, stratum_upper=(0., 1., 1., 1.))
    n = layout.required_trials
    cap = min(MAX_PRESSURE_TRIALS, meter // (horizon + 1) - GAIN_RESETS)
    result = dict(required=n, pressure_resets=0, charged=0, probe_loss=False, ordinary_audit_loss=False,
                  positive_gain_lower=0., approved=False, disposition='budget')
    if n is None or n > cap:
        return policy, result
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    mode_draws = Random(f'positive-retention-mode:{seed}')
    for attempt_index in range(n):
        mode = mode_draws.choices(modes, weights=layout.probabilities, k=1)[0]
        world.task.resets.seed(f'positive-retention-probe:{seed}:{attempt_index}')
        raw = sample(world, checked, policy, mode)
        result['pressure_resets'] += 1
        if raw < baseline:
            result.update(probe_loss=True, disposition='probe_loss', charged=checked.spent)
            return policy, result
    ordinary = []
    for index in range(GAIN_RESETS):
        world.task.resets.seed(f'positive-retention-audit:{seed}:{index}')
        ordinary.append(sample(world, checked, policy, None))
    lower = lower_mean(ordinary, TAIL) - baseline
    ordinary_loss = min(ordinary) < baseline
    approved = lower > 0. and not ordinary_loss
    result.update(charged=checked.spent, ordinary_audit_loss=ordinary_loss, approved=approved,
                  disposition='approved' if approved else 'ordinary_audit', positive_gain_lower=lower)
    if checked.spent > meter:
        raise ValueError('retention must fit within the original remaining interaction allowance')
    return policy, result


def assess(family, law, seed, policy, ceiling):
    world = tasks.Episodes(family, law, 0, f'positive-retention-assess:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        values = [sample(world, checked, policy, None) for _ in range(LEASE)]
        gain = OPERATIONAL * (mean(values) - world.baseline) / (ceiling - world.baseline)
        return gain, any(value < world.baseline for value in values)
    finally:
        world.close()


def evaluate(row):
    family, law, draw = (row[k] for k in ('family', 'regime', 'draw'))
    review = row['arms'][ARMS[-1]]['review']
    if review is None or not row['switch'] <= review['start'] <= row['clocks'][-1]:
        return []
    ticket = tuples(review['original'])
    seed = f'positive-retention:{family}:{law}:{draw}'
    meter = TOTAL - review['start']
    records = []
    for menu in MENUS:
        world = tasks.Episodes(family, law, 0, f'fit:{seed}')
        try:
            policy, evidence = attempt(world, ticket, meter, seed, menu)
        finally:
            world.close()
        gain, loss = assess(family, law, seed, policy, row['ceiling']) if evidence['approved'] else (0., False)
        records.append(dict(family=family, law=law, draw=draw, menu=menu, interaction_reserve=meter,
                            service_oracle_gain_share=gain, any_service_raw_loss=loss, **evidence))
    return records


def examine(job):
    family, shard, source, offset = job
    target = tasks.DRAWS[shard + offset * tasks.SHARDS[family]]
    return [item for row in registered_cases(tasks, ARMS, family, shard, source)
            if row['regime'] in PANEL_LAWS and row['draw'] == target for item in evaluate(row)]


def report(cache, output, workers, *, offset=OFFSET, families=None):
    cache = read_json(cache)
    families = tuple(family for family, spec in tasks.FAMILIES.items() if spec.qualified) if families is None else tuple(families)
    if not families or any(not tasks.FAMILIES[family].qualified for family in families):
        raise ValueError('select at least one qualifying source family')
    jobs = [(family, shard, cache[f'repeat-assurance-shard-{family}-{shard}'], offset)
            for family in families for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [value for group in pool.map(examine, jobs, chunksize=1) for value in group]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
