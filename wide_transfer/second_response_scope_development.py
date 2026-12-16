"""Measure whether timing evidence for a second response separates rare harms."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import allocated_repair_panel as design
from wide_transfer.allocated_repair import ARMS
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import followup_program, restore_trial
from wide_transfer.feedback_composition_guard import feedback_used
from wide_transfer.feedback_role_guard import guarded_policy
from wide_transfer.feedback_role_scope import RoleGuard, feedback_key
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials


METHODS = ('original_scope', 'joint_time_and_role', 'latest_checked_role', 'evaluator_tail_veto')
LAWS = ('dynamics', 'misdirected')
STRATA = tuple(product((False, True), repeat=2))
RESETS, SHARDS = 24, 18


def supported_times(reference, proposal, records, floor):
    benign, adverse = defaultdict(set), defaultdict(set)
    for record in records:
        trial = restore_trial(record)
        observation, evidence = trial.observation
        base = reference.representation.start(observation)
        state = proposal.representation.start(observation)
        found = benign if record[-1] >= floor else adverse
        for remaining, action, outcome in trial.trace:
            if evidence is not None and action != reference.action(base, remaining):
                role = feedback_key(proposal, state, remaining, action, evidence)
                if role is not None and role[-1]:
                    found[role].add(remaining)
            observation, evidence = outcome.observation
            base = reference.representation.advance(base, action, observation)
            state = proposal.representation.advance(state, action, observation)
    checked = {role: times - adverse[role] for role, times in benign.items() if times - adverse[role]}
    return checked, adverse


class SecondResponseGuard(RoleGuard):
    """Alter the scope of the second response while keeping the earlier decisions."""

    def __init__(self, original, method, times, vetoes, latest):
        super().__init__(original.reference, original.proposal, original.horizon, original.known, original.share_roles)
        self.method, self.times, self.vetoes, self.latest = method, times, vetoes, latest
        self.latest_checked = {role: min(ages) for role, ages in times.items()}

    def choice(self, context):
        action, checked, withdrawn = super().choice(context)
        if withdrawn or self.method == METHODS[0]:
            return action, checked, withdrawn
        role = feedback_key(self.proposal, context.proposal, context.remaining, action, context.evidence)
        if role is None or not role[-1]:
            return action, checked, withdrawn
        accepted = True
        if self.method == METHODS[1]:
            accepted = context.remaining in self.times.get(role, ())
        elif self.method == METHODS[2]:
            accepted = (context.remaining >= self.latest_checked.get(role, self.horizon + 1)
                        and context.remaining not in self.vetoes.get(role, ()))
        else:
            accepted = not self.exposes_tail(role, context.remaining)
        if accepted:
            return action, checked, withdrawn
        return self.reference.action(context.reference, context.remaining), context.checked, True

    def exposes_tail(self, role, remaining):
        previous = {self.proposal.base.rules[cue] for cue in role[-1]}
        return (remaining == self.latest and bool(previous & {SECURE, REVERSE}) and role[1] in (SECURE, REVERSE)
                and role[1] not in previous)


def observed_tail(policy, trial):
    guard = policy.base
    context = guard.start(trial.observation)
    for remaining, action, outcome in trial.trace:
        admitted, _, withdrawn = guard.choice(context)
        role = feedback_key(guard.proposal, context.proposal, remaining, action, context.evidence)
        if admitted == action and not withdrawn and role is not None and role[-1] and guard.exposes_tail(role, remaining):
            return 'shared' if DecisionGuard.choice(guard, context)[2] else 'exact'
        context = guard.advance(context, action, outcome.observation)
    return None


def assess(family, law, seed, method, lease, evidence, width, strata):
    world = design.Episodes(family, law, 0, f'second-response-scope:{seed}')
    world.forced = strata
    horizon, floor = world.interface.horizon, world.baseline
    try:
        reference = DeadlineController(design.reference(world))
        original = guarded_policy(reference, lease, horizon).base
        times, vetoes = supported_times(reference, original.proposal, evidence, floor)
        latest = horizon - min(world.task.slots[-1] + 18, world.task.limit - 4)
        candidate = DeadlineController(SecondResponseGuard(original, method, times, vetoes, latest))
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        scores, counts = [], Counter()
        for _ in range(RESETS):
            trial = episode(checked, checked.spent + horizon + 1, candidate)
            if world.blocked or trial.returned < floor:
                raise ValueError('a second-response replay left its protected envelope')
            loss = world.raw < floor
            tail = observed_tail(candidate, trial)
            counts['raw_losses'] += loss
            counts['shared_tail'] += tail == 'shared'
            counts['exact_tail'] += tail == 'exact'
            counts['shared_tail_losses'] += tail == 'shared' and loss
            counts['exact_tail_losses'] += tail == 'exact' and loss
            counts['both_responses'] += feedback_used(candidate, trial)[0] == 2
            scores.append(OPERATIONAL * (world.raw - floor) / width)
        return dict(tests=RESETS, oracle_share=mean(scores), **counts)
    finally:
        world.close()


def evaluate(row):
    family, law, draw = row['family'], row['regime'], row['draw']
    ledger = row['arms'][ARMS[-1]]
    repair = ledger['repair']
    if repair is None or not repair['approved'] or not row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][-1]:
        return []
    lease = live_at(ledger['timeline'], repair['finish'])
    if lease is None or not followup_program(lease[0]) or len(lease[0][1][-1]) != 2:
        return []
    scope = repair['scope_fit']['scope']
    seed = f'{family}:{law}:{draw}'
    width = row['ceiling'] - row['baseline']['value']
    return [dict(family=family, law=law, draw=draw, method=method, stratum=''.join(str(int(value)) for value in stratum),
                 widened_scope=lease[1][-1], **assess(family, law, seed, method, lease, scope, width, stratum))
            for method, stratum in product(METHODS, STRATA)]


def cases(source):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS):
            target = design.DRAWS[shard + 20 * design.SHARDS[family]]
            expected = set(roster(design, family, shard))
            _, rows = verified_shard(source / f'{family}-{shard}.jsonl.gz', seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if expected:
                raise ValueError('the second-response replay omitted an original identity')


def report(source, output):
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [row for batch in pool.map(evaluate, cases(source), chunksize=1) for row in batch]
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'], row['law'], row['method'], row['stratum']].append(row)
    cells, mixture = [], []
    counts = ('tests', 'raw_losses', 'shared_tail', 'exact_tail', 'shared_tail_losses', 'exact_tail_losses', 'both_responses')
    for (family, law, method, stratum), sample in groups.items():
        cells.append(dict(family=family, law=law, method=method, stratum=stratum, eligible=len(sample),
                          widened_scope=sum(row['widened_scope'] for row in sample), oracle_share=mean(row['oracle_share'] for row in sample),
                          **{name: sum(row[name] for row in sample) for name in counts}))
    for family, law, method in product((name for name, spec in design.FAMILIES.items() if spec.qualified), LAWS, METHODS):
        probabilities = design.MECHANISMS[family].ordinary
        weights = [prod(prob if active else 1. - prob for prob, active in zip(probabilities, stratum, strict=True))
                   for stratum in STRATA]
        group = sorted((cell for cell in cells if (cell['family'], cell['law'], cell['method']) == (family, law, method)),
                       key=lambda cell: cell['stratum'])
        if len(group) != len(STRATA) or len({cell['eligible'] for cell in group}) != 1:
            raise ValueError('all methods must assess the same disclosed repair draws and forced laws')
        mixture.append(dict(family=family, law=law, method=method, eligible=group[0]['eligible'],
                            oracle_share=sum(weight * cell['oracle_share'] for weight, cell in zip(weights, group, strict=True)),
                            raw_episode_risk=sum(weight * cell['raw_losses'] / cell['tests']
                                                 for weight, cell in zip(weights, group, strict=True))))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'strata.csv', cells)
    write_csv(output / 'cells.csv', mixture)
    write_csv(output / 'challenge-projections.csv', projections(rows))


def projections(rows):
    per_draw, result = defaultdict(list), []
    for row in rows:
        if row['law'] == 'misdirected' and row['method'] == METHODS[0]:
            per_draw[row['family'], row['draw']].append(row)
    for family, task in design.MECHANISMS.items():
        relevant = [group for (name, _), group in per_draw.items() if name == family]
        if not relevant:
            continue
        modes = {'ordinary': task.ordinary, 'available_challenge': (task.aligned[0], task.ordinary[1]),
                 'simulator_aligned_pressure': task.aligned}
        for mode, rates in modes.items():
            harm = []
            for group in relevant:
                weighted = 0.
                for row in group:
                    weight = prod(prob if active == '1' else 1. - prob for prob, active in zip(rates, row['stratum'], strict=True))
                    weighted += weight * (row['shared_tail_losses'] + row['exact_tail_losses']) / row['tests']
                harm.append(weighted)
            result.append(dict(family=family, mode=mode, draws=len(harm), late_harm_per_episode=mean(harm),
                               any_late_harm_in_384=mean(1. - (1. - rate)**384 for rate in harm)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
