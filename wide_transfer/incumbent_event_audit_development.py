"""Measure a separate gain comparator and harm exposure reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import log
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.special import logsumexp

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.disagreement_event_development import assess, restore_feedback, scope
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_bank_quality_development import event_banks
from wide_transfer.feedback_role_guard import ROLE_TRIALS
from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.gain_allocation import ARMS as ALLOCATIONS, BET_FRACTIONS, AllocatedGate
from wide_transfer.guarded_transfer import SCOPE_EPISODES
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_repair import AUDIT_TAIL
from wide_transfer.protected_prefix_study import roster
from wide_transfer.protected_prefix_transfer import ARMS
from wide_transfer.shared_event_bank_development import rank, screen
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import CLOCK


LAWS = ('dynamics', 'misdirected')
METHODS = ('incumbent', 'retreat_comparator', 'incumbent_comparator')
FUTILITY = 'incumbent_comparator_with_futility'
SHARDS = 18
RELATIVE_GAIN, ABSOLUTE_GAIN = .005, .02
TRIALS = CLOCK[1] - SCOPE_EPISODES - ROLE_TRIALS


def fitted_scope(family, law, seed, reference, candidate):
    world = design.Episodes(family, law, 0, f'current-scope:{seed}')
    try:
        augmented = EvidenceEpisodes(world, world.read_before_action)
        return scope(augmented, reference, candidate, world.interface.horizon, world.baseline, lambda trial: world.raw)
    finally:
        world.close()


class GainFutility:
    """Test for a negative gain only on histories shared up to disagreement."""

    def __init__(self, floor):
        self.center_weight = 2
        self.center_total = 2 * floor
        self.wealth = np.zeros(len(BET_FRACTIONS))

    def update(self, trial):
        center = self.center_total / self.center_weight
        if trial.disagreement:
            contrast = (1 - 2 * int(trial.candidate)) * (trial.value - center)
            self.wealth += np.log1p(BET_FRACTIONS * contrast)
        if not trial.candidate:
            self.center_weight += 1
            self.center_total += trial.value

    def stop(self, gains, remaining):
        if logsumexp(self.wealth) - log(len(self.wealth)) >= -log(AUDIT_TAIL):
            return 'negative_gain'
        best = 2. * max(gains.floor, 1. - gains.floor)
        upper = gains.gain_wealth + remaining * np.log1p(BET_FRACTIONS * (best - gains.gain) / (gains.gain + best))
        return None if gains.approve(upper) else 'insufficient_time'


def check(family, law, seed, candidate, comparison, retreat, margin, *, stop_unpromising=False):
    """Compare gain to the current comparator and raw exposure to retreat."""
    world = design.Episodes(family, law, 0, f'current-audit:{seed}')
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    horizon = world.interface.horizon
    gains = AllocatedGate(world.baseline, AUDIT_TAIL, ALLOCATIONS[0], gain=margin)
    harm = AllocatedGate(world.baseline, AUDIT_TAIL, ALLOCATIONS[0], reject_unsafe=True)
    choices = comparison, candidate
    random = Random(f'current-audit-assignment:{seed}')
    approved = False
    futility = GainFutility(world.baseline) if stop_unpromising else None
    termination = None
    try:
        for trial_index in range(TRIALS):
            branch = random.getrandbits(1)
            trial = episode(checked, checked.spent + horizon + 1, choices[branch])
            if not trial.trace or not trial.trace[-1][2].done or trial.returned < world.baseline or world.blocked:
                raise ValueError('the comparative audit must retain complete protected episodes')
            exposure = bool(branch and changed_decision(trial, retreat))
            differs = changed_decision(trial, choices[1 - branch])
            outcomes = world.raw, trial.returned, world.spent
            gain_sample = AuditEpisode(bool(branch), differs, *outcomes)
            gains.add(gain_sample, .5)
            harm.add(AuditEpisode(bool(branch), exposure, *outcomes), .5)
            if harm.rejected():
                break
            approved = (gains.approve(gains.gain_wealth) and harm.approve(harm.harm_wealth)
                        and harm.approve(harm.exposed_wealth))
            if approved:
                break
            if futility is not None:
                futility.update(gain_sample)
                termination = futility.stop(gains, TRIALS - trial_index - 1)
                if termination is not None:
                    break
        return approved, trial_index + 1, world.spent, harm.losses[0], harm.size[1], termination
    finally:
        world.close()


def evaluate(request):
    row, stopping = request
    methods = (*METHODS, FUTILITY) if stopping else METHODS
    family, law, draw = row['family'], row['regime'], row['draw']
    arm = row['arms'][ARMS[2]]
    repair, clock = arm['repair'], row['clocks'][1]
    lease = live_at(arm['timeline'], clock)
    if not (lease is not None and repair is not None and repair['approved'] and repair['parent'] is not None
            and row['switch'] <= repair['start'] <= repair['finish'] <= clock
            and lease == live_at(arm['timeline'], repair['finish'])):
        return [dict(family=family, law=law, draw=draw, method=method, eligible=False) for method in methods]
    seed = f'archived-incumbent-audit:{family}:{law}:{draw}'
    width = row['ceiling'] - row['baseline']['value']
    world = design.Episodes(family, law, 0, f'current-screen:{seed}')
    horizon = world.interface.horizon
    try:
        reference = DeadlineController(design.reference(world))
        retreat = DeadlineController(DecisionGuard(reference, reference, horizon, {}, True))
        bank = event_banks(reference, repair['parent'], repair['event_evidence'], horizon)['routed_repeats']
        full = [restore_feedback(candidate, lease[0], horizon) for candidate in bank]
        records = screen(world, full, seed)
        selection, _ = rank(records, len(full), [0.] * len(records), ('point', 'penalized'))
        index = selection['point']
        screening = world.spent
    finally:
        world.close()
    incumbent = fitted_scope(family, law, seed, reference, full[0])
    accepted, trials, cost, protected_losses, exposed, _ = check(family, law, seed, incumbent, retreat, retreat, ABSOLUTE_GAIN)
    incumbent_value, incumbent_losses = assess(family, law, seed, incumbent, width) if accepted else (0., 0)
    choices = {method: (accepted, False, trials, cost, protected_losses, exposed, incumbent_value, incumbent_losses, None)
               for method in methods}
    if index:
        candidate = fitted_scope(family, law, seed, reference, full[index])
        assessed, raw_losses = assess(family, law, seed, candidate, width)
        for method in methods[1:]:
            use_incumbent = method != 'retreat_comparator' and accepted
            comparator = incumbent if use_incumbent else retreat
            margin = RELATIVE_GAIN if use_incumbent else ABSOLUTE_GAIN
            approved, used, spent, losses, exposed, stopped = check(family, law, seed, candidate, comparator, retreat,
                                                                    margin, stop_unpromising=method == FUTILITY and use_incumbent)
            value, raw = (assessed, raw_losses) if approved else (incumbent_value, incumbent_losses)
            choices[method] = approved or accepted, approved, used, spent, losses, exposed, value, raw, stopped
    results = []
    for method, (valid, replaced, used, spent, losses, exposed, value, losses_out, stopped) in choices.items():
        results.append(dict(family=family, law=law, draw=draw, method=method, eligible=True, nominated=bool(index),
                            approved=valid, replaced=replaced, trials=used, interactions=spent, protected_losses=losses,
                            retreat_exposed=exposed, released_gain=value, released_losses=losses_out, screening=screening))
        if stopping:
            results[-1]['negative_gain_stop'] = stopped == 'negative_gain'
            results[-1]['insufficient_time_stop'] = stopped == 'insufficient_time'
    return results


def cases(source, stopping):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS):
            pending = set(roster(design, family, shard))
            target = design.DRAWS[shard + (8 + stopping) * design.SHARDS[family]]
            path = source / f'{family}-{shard}.jsonl.gz'
            _, rows = verified_shard(path, seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                pending.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row, stopping
            if pending:
                raise ValueError(f'the original archive omitted registered identities in {path.name}')


def report(source, output, futility):
    methods = (*METHODS, FUTILITY) if futility else METHODS
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(evaluate, cases(source, futility), chunksize=1) for row in group]
    cells = []
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law, method in product(LAWS, methods):
            group = [row for row in rows if (row['family'], row['law'], row['method']) == (family, law, method)]
            if len(group) != SHARDS:
                raise ValueError('the comparative audit omitted a disclosed draw')
            active = [row for row in group if row['eligible']]
            nominated = [row for row in active if row['nominated']]
            means = ('released_gain', 'interactions', 'retreat_exposed')
            counts = ('replaced', 'approved', 'protected_losses', 'released_losses')
            if futility:
                counts += ('negative_gain_stop', 'insufficient_time_stop')
            cells.append(dict(family=family, law=law, method=method, draws=len(group), eligible=len(active),
                              nominated=len(nominated), **{key: mean(row[key] for row in active) for key in means},
                              **{key: sum(row[key] for row in active) for key in counts},
                              candidate_audit_charge=mean(row['interactions'] for row in nominated) if nominated else None))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--futility', action='store_true')
    report(**vars(parser.parse_args()))
