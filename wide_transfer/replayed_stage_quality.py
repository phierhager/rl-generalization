"""Measure causal stage substitutions on disclosed active repair draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import protected_prefix_panel as design
from wide_transfer.allocated_repair_panel import PublicRepairWitness
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import compile_program
from wide_transfer.feedback_role_guard import guarded_policy
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.protected_prefix_transfer import ARMS
from wide_transfer.transport_learner import CheckedTrials


RESETS = 32
LAWS = ('dynamics', 'misdirected')
SUBSTITUTIONS = {
    'guarded': frozenset(),
    'without_guard': frozenset(),
    'first_commitment': frozenset(('first',)),
    'event_command': frozenset(('event',)),
    'late_feedback': frozenset(('feedback',)),
    'first_and_event': frozenset(('first', 'event')),
    'all_fixed': frozenset(('first', 'event', 'feedback')),
}


class StagePolicy:
    """Choose the controller by the public age, and update both histories."""

    def __init__(self, learned, witness, horizon, late, use_fixed):
        self.learned, self.witness = learned, witness
        self.horizon, self.late, self.use_fixed = horizon, late, use_fixed
        self.fallback = learned.fallback
        self.representation, self.guards, self.table = self, {}, {}

    def start(self, observation):
        return self.learned.representation.start(observation), self.witness.representation.start(observation)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        age = self.horizon - remaining
        if age < self.late - 4:
            stage = 'first'
        elif age < self.late + 8:
            stage = 'event'
        else:
            stage = 'feedback'
        if stage in self.use_fixed:
            return self.witness.action(context[1], remaining)
        return self.learned.action(context[0], remaining)

    def advance(self, context, action, observation):
        return (self.learned.representation.advance(context[0], action, observation),
                self.witness.representation.advance(context[1], action, observation))


def assessment(family, law, seed, lease, mode):
    world = design.Episodes(family, law, 0, seed)
    horizon = world.interface.horizon
    try:
        reference = DeadlineController(design.reference(world))
        if mode == 'guarded':
            policy = guarded_policy(reference, lease, horizon)
        else:
            learned = compile_program(reference, lease[0], horizon)
            witness = PublicRepairWitness(world, law)
            policy = DeadlineController(StagePolicy(learned, witness, horizon, world.task.slots[-1],
                                                    SUBSTITUTIONS[mode]))
        environment = EvidenceEpisodes(world, world.read_before_action) if mode == 'guarded' else world
        checked = CheckedTrials(environment)
        returns = []
        for _ in range(RESETS):
            episode(checked, world.spent + horizon + 1, policy)
            returns.append(world.raw)
        losses = [value < world.baseline for value in returns]
        if world.blocked or any(not 0 <= value <= world.task.ceiling + 1e-12 for value in returns):
            raise ValueError('the retrospective assessment left its registered outcome envelope')
        return mean(returns) - world.baseline, sum(losses), losses[0]
    finally:
        world.close()


def examine(source):
    family, law, draw = (source[key] for key in ('family', 'regime', 'draw'))
    record = source['arms'][ARMS[2]]
    repair, clock = record['repair'], source['clocks'][1]
    lease = live_at(record['timeline'], clock)
    active = (lease is not None and repair is not None and repair['approved']
              and source['switch'] <= repair['start'] <= repair['finish'] <= clock
              and lease == live_at(record['timeline'], repair['finish']))
    row = dict(family=family, law=law, draw=draw, active=active)
    if not active:
        return row
    width = source['ceiling'] - source['baseline']['value']
    outcome_seed = f'archived-stage-quality:{family}:{law}:{draw}'
    for mode in SUBSTITUTIONS:
        gain, losses, first_harm = assessment(family, law, outcome_seed, lease, mode)
        row.update({f'{mode}_share': gain * OPERATIONAL / width, f'{mode}_raw_losses': losses,
                    f'{mode}_first_harm': first_harm})
    return row


def cases(source):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(design.SHARDS[family]):
            path = source / f'{family}-{shard}.jsonl.gz'
            expected = set(roster(design, family, shard))
            _, rows = verified_shard(path, seal)
            for row in rows:
                identity = tuple(row[key] for key in ('family', 'regime', 'draw'))
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == design.DRAWS[shard]:
                    yield row
            if expected:
                raise ValueError(f'original source is incomplete at {family}/{shard}')


def summarize(rows):
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law in LAWS:
            population = [row for row in rows if row['family'] == family and row['law'] == law]
            sample = [row for row in population if row['active']]
            for mode in SUBSTITUTIONS:
                yield dict(family=family, law=law, mode=mode, draws=len(population), active=len(sample),
                           fresh_resets=len(sample) * RESETS,
                           mean_oracle_share=mean(row[f'{mode}_share'] for row in sample),
                           paired_gain_share=mean(row[f'{mode}_share'] - row['without_guard_share'] for row in sample),
                           raw_losses=sum(row[f'{mode}_raw_losses'] for row in sample),
                           first_harm=sum(row[f'{mode}_first_harm'] for row in sample))


def report(source, output):
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(examine, cases(source), chunksize=2))
    expected = len(LAWS) * sum(design.SHARDS[family] for family, spec in design.FAMILIES.items() if spec.qualified)
    if len(rows) != expected:
        raise ValueError('the disclosed diagnostic changed its original strided identities')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', list(summarize(rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    report(**vars(parser.parse_args()))
