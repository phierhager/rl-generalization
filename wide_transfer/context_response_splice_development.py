"""Compare matched late-response and earlier-decision substitutions on disclosed tasks."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import read_csv, read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_repair import ARMS, context_ticket, controller, proposal
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.transport_learner import CheckedTrials


DRAWS_PER_GROUP, RESETS = 12, 48
LAW = 'dynamics'
METHODS = {'learned': (False, False), 'nonresponse_witness': (True, False),
           'response_witness': (False, True), 'witness': (True, True)}


class SplicedPolicy:
    def __init__(self, learned, witness, ready, use_witness):
        self.learned, self.witness = learned, witness
        self.ready, self.use_witness = ready, use_witness
        self.representation, self.fallback, self.guards, self.table = self, learned.fallback, {}, {}

    def start(self, observation):
        return observation, self.learned.representation.start(observation), self.witness.start(observation)

    def action(self, state, remaining, abort=False):
        observation, learned, witness = state
        if abort:
            return self.fallback
        if self.use_witness[observation == self.ready]:
            return self.witness.action(witness, remaining)
        return self.learned.action(learned, remaining)

    def advance(self, state, action, observation):
        _, learned, witness = state
        return (observation, self.learned.representation.advance(learned, action, observation),
                self.witness.advance(witness, action, observation))


def assess(family, ticket, seed, method):
    world = design.Episodes(family, LAW, 0, seed)
    try:
        horizon, floor = world.interface.horizon, world.baseline
        reference = DeadlineController(design.reference(world))
        native = world
        if method == 'guarded':
            policy = controller(reference, ticket, horizon)
            native = EvidenceEpisodes(world, world.read_before_action)
        else:
            learned = proposal(reference, ticket[1], ticket[2], horizon, True)
            witness = design.witness(world, LAW)
            policy = DeadlineController(SplicedPolicy(learned, witness, world.task.ready, METHODS[method]))
        checked, payoffs = CheckedTrials(native), []
        for reset in range(RESETS):
            world.task.resets.seed(f'{seed}:{reset}')
            trial = episode(checked, checked.spent + horizon + 1, policy)
            if not trial.trace or not trial.trace[-1][-1].done or trial.returned < floor or world.blocked:
                raise ValueError('a diagnostic substitution exceeded the protected interface')
            payoffs.append(world.raw)
        return mean(payoffs), sum(value < floor for value in payoffs)
    finally:
        world.close()


def examine(job):
    family, shard, archive, choices = job
    rows = []
    for row in registered_cases(design, ARMS, family, shard, archive):
        draw = row['draw']
        if row['regime'] != LAW or draw not in choices:
            continue
        ledger = row['arms'][ARMS[-1]]
        ticket = tuples(live_at(ledger['timeline'], row['clocks'][-1]))
        if not context_ticket(ticket) or (choices[draw] and not ticket[2]):
            raise ValueError('the preselected fit comparison needs a live repeating proposal')
        seed = f'context-response-splice:{family}:{draw}'
        baseline = row['baseline']['value']
        width = row['ceiling'] - baseline
        for name in ('guarded', *METHODS):
            payout, losses = assess(family, ticket, seed, name)
            rows.append(dict(family=family, draw=draw, both_fit=choices[draw], arm=name, resets=RESETS,
                             oracle_gain_share=OPERATIONAL * (payout - baseline) / width, raw_losses=losses))
    return rows


def report(cache, diagnostic, output, workers):
    cache = read_json(cache)
    draws = {identity: index for index, identity in enumerate(design.DRAWS)}
    groups, selected = defaultdict(list), defaultdict(dict)
    for row in read_csv(diagnostic):
        if row['law'] == LAW and row['arm'] == ARMS[-1] and row['active'] == row['recertified'] == 'True':
            draw = int(row['draw'])
            if draws[draw] // design.SHARDS[row['family']] < 29:
                groups[row['family'], row['fitted_both'] == 'True'].append(draw)
    for (family, both), names in sorted(groups.items()):
        for draw in Random(f'splice-subset:{family}:{both}').sample(sorted(names), DRAWS_PER_GROUP):
            selected[family, draws[draw] % design.SHARDS[family]][draw] = both
    jobs = [(family, shard, cache[f'context-repair-shard-{family}-{shard}'], choices)
            for (family, shard), choices in sorted(selected.items())]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = [row for batch in pool.map(examine, jobs, chunksize=1) for row in batch]
    if len(results) != 3 * 2 * DRAWS_PER_GROUP * (1 + len(METHODS)):
        raise ValueError('the paired substitution roster changed before assessment')
    write_csv(output, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--diagnostic', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    report(**vars(parser.parse_args()))
