"""Learn a second-response veto after protected tests expose its delayed loss."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from scipy.stats import binomtest

from confirmatory.study import write_csv
from wide_transfer import allocated_repair_panel as design
from wide_transfer.allocated_repair import ARMS
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import followup_program
from wide_transfer.feedback_role_guard import guarded_policy
from wide_transfer.feedback_role_scope import RoleGuard, feedback_key
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.second_response_scope_development import STRATA
from wide_transfer.transport_learner import CheckedTrials


METHODS = ('original_scope', 'available_challenge', 'evaluator_aligned_challenge')
FIT_RESETS, VALIDATION_RESETS, ASSESSMENT_RESETS, SHARDS = 96, 96, 24, 15


class LearnedVeto(RoleGuard):
    """Withdraw only when the fitted second-response age recurs."""

    def __init__(self, original, time):
        super().__init__(original.reference, original.proposal, original.horizon, original.known, original.share_roles)
        self.time = time

    def choice(self, context):
        action, checked, withdrawn = super().choice(context)
        if not withdrawn and context.remaining == self.time:
            role = feedback_key(self.proposal, context.proposal, context.remaining, action, context.evidence)
            if role is not None and role[-1]:
                return self.reference.action(context.reference, context.remaining), context.checked, True
        return action, checked, withdrawn


def second_response_time(policy, trial):
    guard = policy.base
    context = guard.start(trial.observation)
    for remaining, action, outcome in trial.trace:
        allowed, _, withdrawn = guard.choice(context)
        if not withdrawn and action == allowed:
            role = feedback_key(guard.proposal, context.proposal, remaining, action, context.evidence)
            if role is not None and role[-1]:
                return remaining
        context = guard.advance(context, action, outcome.observation)
    return None


def observations(family, law, lease, seed, count, mode, veto=None, forced=None, charges=None, rates=None):
    world = design.Episodes(family, law, 0, seed)
    original = guarded_policy(DeadlineController(design.reference(world)), lease, world.interface.horizon)
    policy = original if veto is None else DeadlineController(LearnedVeto(original.base, veto))
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    pressure_rates = world.task.aligned if rates is None else rates
    pressure = Random(f'veto-pressure:{seed}')
    world.set_challenge(mode == METHODS[1])
    try:
        outcomes = []
        for _ in range(count):
            if mode == METHODS[2] or rates is not None:
                world.forced = tuple(pressure.random() < value for value in pressure_rates)
            else:
                world.forced = forced
            trial = episode(checked, checked.spent + world.interface.horizon + 1, policy)
            if world.blocked or trial.returned < world.baseline:
                raise ValueError('the targeted probe left its verified protection interface')
            outcomes.append((world.raw, second_response_time(policy, trial), world.raw < world.baseline))
            if charges is not None:
                charges.append(world.spent)
        return outcomes, world.spent
    finally:
        world.close()


def fit(family, lease, seed, mode):
    sampled, charge = observations(family, 'misdirected', lease, f'fit:{seed}', FIT_RESETS, mode)
    harmed = Counter(time for _, time, loss in sampled if loss and time is not None)
    nomination = max(sorted(harmed), key=harmed.get) if harmed else None
    receipt = dict(fit_interactions=charge, fit_losses=sum(loss for _, _, loss in sampled),
                   fit_losses_after_second=sum(harmed.values()), nominated=nomination, validated=None)
    if nomination is None or harmed[nomination] < 3:
        return receipt
    old, before = observations(family, 'misdirected', lease, f'check:{seed}', VALIDATION_RESETS, mode)
    new, after = observations(family, 'misdirected', lease, f'check:{seed}', VALIDATION_RESETS, mode, veto=nomination)
    avoided = sum(left[-1] and not right[-1] for left, right in zip(old, new, strict=True))
    induced = sum(right[-1] and not left[-1] for left, right in zip(old, new, strict=True))
    pvalue = binomtest(avoided, avoided + induced, alternative='greater').pvalue if avoided + induced else 1.
    receipt.update(avoided=avoided, induced=induced, validation_p=pvalue, validation_interactions=before + after,
                   validated=nomination if pvalue <= .05 else None)
    return receipt


def assess(family, lease, seed, law, width, veto):
    task = design.MECHANISMS[family]
    payoff, harms, exposed = 0., 0., 0
    for stratum in STRATA:
        outcomes, _ = observations(family, law, lease, f'assess:{seed}', ASSESSMENT_RESETS, METHODS[0],
                                   veto=veto, forced=stratum)
        weight = prod(prob if active else 1. - prob for prob, active in zip(task.ordinary, stratum, strict=True))
        payoff += weight * mean(OPERATIONAL * (value - task.baseline) / width for value, _, _ in outcomes)
        harms += weight * mean(loss for _, _, loss in outcomes)
        if stratum == (False, True):
            exposed = sum(loss for _, _, loss in outcomes)
    return dict(oracle_share=payoff, episode_harm=harms, forced_repair_losses=exposed)


def evaluate(row):
    family, draw = row['family'], row['draw']
    arm = row['arms'][ARMS[-1]]
    repair, clock = arm['repair'], row['clocks'][-1]
    if not (repair and repair['approved'] and row['switch'] <= repair['start'] <= repair['finish'] <= clock):
        return []
    lease = live_at(arm['timeline'], repair['finish'])
    if lease is None or not followup_program(lease[0]) or len(lease[0][1][-1]) != 2:
        return []
    seed = f'learned-veto:{family}:{draw}'
    width = row['ceiling'] - row['baseline']['value']
    results = []
    fits = {method: fit(family, lease, seed, method) if method != METHODS[0] else dict(validated=None) for method in METHODS}
    assessed = {}
    for method, law in product(METHODS, ('dynamics', 'misdirected')):
        decision = fits[method]
        veto = decision['validated']
        if (law, veto) not in assessed:
            assessed[law, veto] = assess(family, lease, seed, law, width, veto)
        results.append(dict(family=family, draw=draw, method=method, law=law, **decision, **assessed[law, veto]))
    return results


def cases(source, cohort=21):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS):
            target = design.DRAWS[shard + cohort * design.SHARDS[family]]
            expected = set(roster(design, family, shard))
            _, rows = verified_shard(source / f'{family}-{shard}.jsonl.gz', seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] == 'misdirected' and identity[2] == target:
                    yield row
            if expected:
                raise ValueError('the learned-veto comparison omitted an original identity')


def report(source, output):
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [row for batch in pool.map(evaluate, cases(source), chunksize=1) for row in batch]
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'], row['law'], row['method']].append(row)
    cells = []
    for (family, law, method), sample in groups.items():
        cells.append(dict(family=family, law=law, method=method, eligible=len(sample),
                          validated=sum(row['validated'] is not None for row in sample),
                          fit_losses=sum(row.get('fit_losses', 0) for row in sample),
                          fit_late_losses=sum(row.get('fit_losses_after_second', 0) for row in sample),
                          avoided_validation_losses=sum(row.get('avoided', 0) for row in sample),
                          induced_validation_losses=sum(row.get('induced', 0) for row in sample),
                          oracle_share=mean(row['oracle_share'] for row in sample),
                          episode_harm=mean(row['episode_harm'] for row in sample),
                          forced_repair_losses=sum(row['forced_repair_losses'] for row in sample)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
