"""Localize gain shortfalls using matched stage substitutions on disclosed tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import history_repair_panel as design
from wide_transfer.anticipatory_probe_development import ASSESSMENTS, SHARDS
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.decision_history import MAX_RESPONSES, METHODS
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair import controller, history_ticket, proposal
from wide_transfer.history_repair_study import tuples
from wide_transfer.history_repair_tasks import KEEP
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.transport_learner import CheckedTrials


LAWS = ('dynamics', 'aliased', 'misdirected')
STAGES = ('commitment', 'arrival', 'response')
MODES = {
    '+'.join(stage for stage, replace in zip(STAGES, choices, strict=True) if replace) or 'unguarded': choices
    for choices in product((False, True), repeat=len(STAGES))
}


class Substitute:
    """Select a policy by decision age while both policies see the same public path."""

    def __init__(self, world, learned, law, replace, cap=None):
        self.learned, self.witness = learned, design.witness(world, law)
        self.middle, self.late = world.task.slots[1:]
        self.replace, self.cap = replace, cap
        self.fallback = learned.fallback
        self.representation, self.guards, self.table = self, {}, {}

    def start(self, observation):
        return self.learned.representation.start(observation), self.witness.start(observation), frozenset()

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        actual, known, used = state
        age, _, _ = known
        stage = 0 if age <= self.middle else 1 if age <= self.late + 4 else 2
        if not self.replace[stage]:
            return self.learned.action(actual, remaining)
        action = self.witness.action(known, remaining)
        if stage == 2 and self.cap is not None and (action in used or len(used) >= self.cap):
            return KEEP
        return action

    def advance(self, state, action, observation):
        actual, known, used = state
        age, _, _ = known
        if self.cap is not None and age > self.late + 4 and action != KEEP:
            used = used | {action}
        return (self.learned.representation.advance(actual, action, observation),
                self.witness.advance(known, action, observation), used)


def assess(family, law, seed, ticket, mode):
    world = design.Episodes(family, law, 0, seed)
    try:
        horizon = world.interface.horizon
        reference = DeadlineController(design.reference(world))
        environment = world
        if mode == 'guarded':
            policy = controller(reference, ticket, horizon)
            environment = EvidenceEpisodes(world, world.read_before_action)
        elif mode == 'parent':
            policy = DeadlineController(compile_program(reference, ticket[1], horizon))
        else:
            learned = proposal(reference, ticket[1], ticket[2], horizon)
            cap = MAX_RESPONSES if mode == 'capped_witness' else None
            choices = MODES[mode] if cap is None else (True,) * len(STAGES)
            policy = DeadlineController(Substitute(world, learned, law, choices, cap))
        checked = CheckedTrials(environment)
        outcomes = []
        for _ in range(ASSESSMENTS):
            trial = episode(checked, checked.spent + horizon + 1, policy)
            if world.blocked or trial.returned < world.baseline or not 0 <= world.raw <= 1:
                raise ValueError('a substitution left its protected outcome envelope')
            outcomes.append(world.raw)
        return mean(outcomes), sum(value < world.baseline for value in outcomes)
    finally:
        world.close()


def evaluate(source):
    family, law, draw = (source[key] for key in ('family', 'regime', 'draw'))
    ledger = source['arms'][METHODS[-1]]
    repair, clock = ledger['repair'], source['clocks'][-1]
    ticket = live_at(ledger['timeline'], clock)
    active = (history_ticket(ticket) and repair is not None and repair['parent'] is not None and repair['approved']
              and source['switch'] <= repair['start'] <= repair['finish'] <= clock
              and ticket == live_at(ledger['timeline'], repair['finish']))
    if not active:
        return dict(family=family, law=law, draw=draw, active=False), []
    seed = f'history-stage-development:{family}:{law}:{draw}'
    floor = source['baseline']['value']
    width = source['ceiling'] - floor
    rows = []
    for mode in ('guarded', 'parent', *MODES, 'capped_witness'):
        value, losses = assess(family, law, seed, tuples(ticket), mode)
        rows.append(dict(family=family, law=law, draw=draw, mode=mode,
                         oracle_gain_share=OPERATIONAL * (value - floor) / width, raw_losses=losses))
    return dict(family=family, law=law, draw=draw, active=True), rows


def cases(source):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for shard in range(SHARDS):
            target = design.DRAWS[shard + 24 * design.SHARDS[family]]
            expected = set(roster(design, family, shard))
            _, rows = verified_shard(source / f'{family}-{shard}.jsonl.gz', seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == target:
                    yield row
            if expected:
                raise ValueError('a disclosed source shard omitted original outcomes')


def report(source, output, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(evaluate, cases(source)))
    eligibility = [active for active, _ in batches]
    draws = [row for _, batch in batches for row in batch]
    control = {(row['family'], row['law'], row['draw']): row['oracle_gain_share']
               for row in draws if row['mode'] == 'unguarded'}
    cells = []
    for family, law in sorted({(row['family'], row['law']) for row in eligibility}):
        eligible = [row for row in eligibility if (row['family'], row['law']) == (family, law)]
        for mode in ('guarded', 'parent', *MODES, 'capped_witness'):
            group = [row for row in draws if (row['family'], row['law'], row['mode']) == (family, law, mode)]
            if len(group) != sum(row['active'] for row in eligible):
                raise ValueError('a substitution changed its paired roster')
            if group:
                gain = mean(row['oracle_gain_share'] for row in group)
                difference = mean(row['oracle_gain_share'] - control[family, law, row['draw']] for row in group)
                cells.append(dict(family=family, law=law, mode=mode, draws=len(eligible), active=len(group),
                                  resets=len(group) * ASSESSMENTS, oracle_gain_share=gain, paired_lift=difference,
                                  raw_losses=sum(row['raw_losses'] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'eligibility.csv', eligibility)
    write_csv(output / 'draws.csv', draws)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    report(args.source, args.output, args.workers)
