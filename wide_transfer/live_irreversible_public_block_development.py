"""Nominate inferred commitment-block policies from the existing live fitting tape."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import irreversible_public_block_development as blocks
from wide_transfer import live_unpaired_public_chart_development as base


CONTROL, PROGRAM = ARMS = base.CHART, 'live_inferred_public_block'
MODE, NAME = 'checked_public_commitment_block', 'group_commitment_block'
NAMESPACE = 'engineering-live-irreversible-public-block'
DRAWS = range(2310150, 2310158)
ORIGINAL_ATTEMPT, ORIGINAL_EXECUTABLE, ORIGINAL_RESTORE = base.Attempt, base.executable, base.restore
live = base.live


class Policy:
    guards, table = {}, {}

    def __init__(self, block, plan, reference):
        self.block, self.plan, self.reference = block, dict(plan), reference
        self.fallback, self.representation = reference.fallback, self

    def step(self, state, observation, context):
        stage, binding, _, _ = state
        word = blocks.credit.unwrap(observation)
        if stage == -2 or word == self.block.idle:
            return stage, binding, None, context
        if stage == -1 and word not in self.block.suffix:
            binding = self.begin_block(word)
            return 0, binding, binding[0] if binding else None, context
        if stage >= 0 and word == self.block.suffix[stage]:
            following = -1 if stage + 1 == len(self.block.suffix) else stage + 1
            return following, binding, binding[stage+1] if binding else None, context
        return -2, None, None, context

    def begin_block(self, word):
        return self.plan.get(word)

    def start(self, observation):
        return self.step((-1, None, None, None), observation, self.reference.representation.start(observation))

    def advance(self, state, command, observation):
        context = self.reference.representation.advance(state[-1], command, observation)
        return self.step(state, observation, context)

    def action(self, state, remaining, abort=False):
        stage, _, action, context = state
        if abort or stage == -2:
            return self.fallback
        return action if action is not None else self.reference.action(context, remaining)

    def contradiction(self, state, command, outcome):
        return not outcome.done and state[0] != -2 and self.advance(state, command, outcome.observation)[0] == -2

    def record(self):
        return dict(block=(self.block.idle, self.block.suffix), plan=tuple(self.plan.items()), fallback=self.fallback)


def executable(candidate):
    actor = candidate.base
    if isinstance(actor, Policy):
        data = (actor.block.idle, actor.block.suffix), tuple(actor.plan.items())
        return (((live.TAG, MODE, data), ()),)
    return ORIGINAL_EXECUTABLE(candidate)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, data = rules[0][0]
    if tag != live.TAG or mode != MODE:
        return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    (idle, suffix), plan = data
    return live.DeadlineController(Policy(blocks.Block(idle, tuple(suffix)),
                                          tuple((word, tuple(commands)) for word, commands in plan), reference))


def fit_programs(block, histories, commands):
    if not 2 <= len(commands) <= 4:
        return None
    records = blocks.complete_programs(block, histories, commands)
    if not records:
        return None
    width = len(block.suffix) + 1
    labels = tuple(sorted({label for visits, _ in records for label, _ in visits}))
    options = tuple(product(range(len(commands)), repeat=width))
    fields = blocks.features(labels, options, len(commands))
    weights, _ = blocks.fit(records, fields)
    scores = np.asarray([[float(fields[label, program] @ weights) for program in options] for label in labels])
    bank = blocks.ranking.choose_bank(scores)
    ranks = scores[:, bank].argmax(axis=1)
    programs = tuple(tuple(commands[index] for index in options[choice]) for choice in bank)
    return labels, programs, ranks


def fit_offer(block, histories, commands):
    fitted = fit_programs(block, histories, commands)
    if fitted is None:
        return ()
    labels, programs, ranks = fitted
    return tuple((label, programs[choice]) for label, choice in zip(labels, ranks, strict=True))


class ProgramOffers:
    def propose(self, trials, reference, commands, seed):
        original = base.proposals.propose
        start = len(self.events)
        checked = planned = False

        def propose(history, allowed, reference_policy, horizon, floor, child_seed):
            nonlocal checked, planned
            candidates, status = original(history, allowed, reference_policy, horizon, floor, child_seed)
            if any(name.startswith('group_') for name in candidates):
                return candidates, status
            paths = tuple(tuple(map(blocks.credit.unwrap, words[:len(actions)]))
                          for words, actions, _ in history[:blocks.SCOUTS])
            block = blocks.infer(paths)
            if block is None:
                return candidates, status
            checked = True
            plan = fit_offer(block, history, allowed)
            if plan:
                candidates[NAME] = live.DeadlineController(Policy(block, plan, reference_policy))
                planned = True
            return candidates, status

        with patch.object(base.proposals, 'propose', propose):
            program, reason = super().propose(trials, reference, commands, seed)
        if len(self.events) > start:
            self.events[-1].update(block_checked=checked, block_offered=planned,
                                   block_nomination=bool(program and program[0][0][1] == MODE))
        return program, reason


class Attempt(ProgramOffers, ORIGINAL_ATTEMPT):
    pass


def collect(panel, identity, arm):
    if arm == CONTROL:
        return base.collect(panel, identity, CONTROL, NAMESPACE)
    with patch.multiple(base, Attempt=Attempt, executable=executable, restore=restore):
        return base.collect(panel, identity, PROGRAM, NAMESPACE)


def evaluate(case):
    module, identity = case
    panel = import_module(module)
    header, ordinary = collect(panel, identity, CONTROL)
    matched, block = collect(panel, identity, PROGRAM)
    if header != matched:
        raise ValueError('both arms require the same edit, scope and score clocks')
    result = dict(header, arms={CONTROL: ordinary, PROGRAM: block})
    rows = base.service.trace_receipts(result)
    for row in rows:
        if row['refused']:
            continue
        trace = result['arms'][row['arm']]
        events = trace['binding_events']
        starts = {event['start'] for event in events if event.get('block_nomination')}
        approved = [trial for trial in trace['trials'] if trial['start'] in starts and trial['approval']]
        row.update(block_verified=sum(bool(event.get('block_checked')) for event in events),
                   block_offered=sum(bool(event.get('block_offered')) for event in events),
                   block_nominated=len(starts), block_approved=len(approved),
                   block_fresh=sum(trial['start'] >= result['switch'] and bool(trial['repair_challenges'])
                                   for trial in approved),
                   cumulative=trace['cumulative_gain'], exposed=trace['exposed'],
                   assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()))
    return rows


def cases(draws):
    original, additional = blocks.credit.panel, blocks.earlier.additional
    positive = ((original, blocks.credit.order.disclosed.FILTER), (original, blocks.credit.order.disclosed.SOLITAIRE),
                (additional, blocks.earlier.DICTIONARY), (additional, blocks.earlier.OH_HELL))
    for panel, family in positive:
        for law, draw in product(base.LAWS, draws):
            yield panel.__name__, (family, law, draw)
    for family, law, draw in product(sorted(original.NOMINATIONS.keys() - {name for _, name in positive}),
                                     ('stationary', 'observation', 'misdirected'), draws):
        yield original.__name__, (family, law, draw)
    for law in original.regimes(original.REFUSAL):
        yield original.__name__, (original.REFUSAL, law, draws[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases(DRAWS[:1] if args.smoke else DRAWS))
                                for row in group])
