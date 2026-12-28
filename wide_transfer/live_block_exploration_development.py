"""Reallocate existing live scouts to complete programs after checking block structure."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_irreversible_public_block_development as service


CONTROL, SHARED, SHORTLIST = ARMS = service.PROGRAM, 'live_shared_block_exploration', 'live_shortlisted_block_exploration'
NAMESPACE = 'engineering-live-block-exploration'
DRAWS = range(2310240, 2310248)
SCOUT_STAGE = 'group_stage_scout'
FOLLOWUP = 'repeated_group_stage_fit'
MIN_FIT = 16


class ProgramScout(service.Policy):
    def __init__(self, block, programs, reference, seed, shared):
        super().__init__(block, (), reference)
        self.programs, self.random, self.shared = programs, Random(seed), shared
        self.current = None

    def start(self, observation):
        if self.shared:
            self.current = self.random.choice(self.programs)
        return super().start(observation)

    def begin_block(self, _word):
        return self.current if self.shared else self.random.choice(self.programs)


class ProgramExploration:
    shortlist = False

    def propose(self, trials, reference, commands, seed):
        original = trials.gather
        first = service.blocks.SCOUTS
        histories, prior, wide, narrow = [], len(self.events), 0, 0
        structure, options = None, ()

        def scout(actor, count, stage):
            nonlocal structure, options, wide, narrow
            if count <= 0 or stage not in (SCOUT_STAGE, FOLLOWUP):
                return original(actor, count, stage)
            leading = min(count, max(0, first-len(histories)))
            logged = list(original(actor, leading, stage)) if leading else []
            histories.extend(service.live.histories(logged))
            if leading and len(histories) == first:
                paths = tuple(tuple(map(service.blocks.credit.unwrap, words[:len(actions)]))
                              for words, actions, _ in histories)
                structure = service.blocks.infer(paths)
                state = reference.representation.start(histories[0][0][0])
                neutral = reference.action(state, trials.span-1)
                commands_for_block = tuple(command for command in commands if command != neutral)
                if structure and 2 <= len(commands_for_block) <= 3:
                    options = tuple(product(commands_for_block, repeat=1+len(structure.suffix)))
            remaining = count - leading
            if not remaining or not trials.clean:
                return logged
            fitted = None
            if options and self.shortlist and stage == FOLLOWUP and len(histories) >= MIN_FIT:
                fitted = service.fit_programs(structure, histories, commands)
            if options:
                source = fitted[1] if fitted is not None else options
                query = ProgramScout(structure, source, reference, f'{seed}:{stage}:{len(histories)}',
                                     shared=fitted is None)
                actor = service.live.DeadlineController(query)
            later = list(original(actor, remaining, stage))
            histories.extend(service.live.histories(later))
            if fitted is not None:
                narrow += len(later)
            elif options:
                wide += len(later)
            return logged + later

        with patch.object(trials, 'gather', scout):
            proposal, result = super().propose(trials, reference, commands, seed)
        if len(self.events) > prior:
            self.events[-1].update(shared_program_resets=wide, shortlist_program_resets=narrow)
        return proposal, result


class Attempt(ProgramExploration, service.Attempt):
    pass


class ShortlistAttempt(Attempt):
    shortlist = True


def collect(panel, identity, arm):
    method = {CONTROL: service.Attempt, SHARED: Attempt, SHORTLIST: ShortlistAttempt}[arm]
    with patch.multiple(service.base, Attempt=method, executable=service.executable, restore=service.restore):
        return service.base.collect(panel, identity, arm, NAMESPACE)


def evaluate(case):
    module, identity = case
    panel = import_module(module)
    shared, traces = None, {}
    for arm in ARMS:
        header, traces[arm] = collect(panel, identity, arm)
        if shared is not None and header != shared:
            raise ValueError('the comparison must share the original exposure, edit and assessment clocks')
        shared = header
    rows = service.base.service.trace_receipts(dict(shared, arms=traces))
    for row in rows:
        if row['refused']:
            continue
        trace = traces[row['arm']]
        events = trace['binding_events']
        candidates = {event['start'] for event in events if event.get('block_nomination')}
        approvals = [record for record in trace['trials'] if record['start'] in candidates and record['approval']]
        row.update(shared_resets=sum(event.get('shared_program_resets', 0) for event in events),
                   shortlist_resets=sum(event.get('shortlist_program_resets', 0) for event in events),
                   fit_tries=len(events), program_approvals=len(approvals),
                   fresh_programs=sum(record['start'] >= shared['switch'] and bool(record['repair_challenges'])
                                      for record in approvals),
                   cumulative=trace['cumulative_gain'], exposed=trace['exposed'],
                   assessment_loss=any(clock['raw_loss'] for clock in trace['scores'].values()))
    return rows


def cases(draws):
    roster = service.cases(draws)
    laws = ('stationary', 'objective', 'observation', 'aliased', 'misdirected')
    for module, (family, law, draw) in roster:
        if law in (*laws, 'unspecified', 'misdeclared'):
            yield module, (family, law, draw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases(DRAWS[:1] if args.smoke else DRAWS))
                                for row in group])
