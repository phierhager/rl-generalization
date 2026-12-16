"""Discover and fit a persistent reply stream before an irregular public commitment."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_history_reuse_external as design
from wide_transfer import public_joint_reply_development as evidence
from wide_transfer import randomized_return_rules_study as protected
from wide_transfer.evidence_selected_control import Trials


FAMILY = design.tasks.FILTER
TAG = 'persistent_asynchronous_readout'
PASSIVE, SURVEY, FIT = 12, 12, 48
MIN_READS, STABILITY = 8, .65


class SignalController(evidence.TimedProbe):
    def __init__(self, reference, request, idle, command, *, labels=(), decide=None, history=True, measured=True):
        super().__init__(reference, (), None, evidence=measured)
        self.request, self.idle, self.command = request, idle, command
        self.labels, self.decide, self.history = labels, decide, history
        self.index = {label: rank for rank, label in enumerate(labels)}

    def start(self, observation):
        self.choice = None
        self.observed = 0
        word = self.reading(observation)
        return super().start(observation), (0,)*len(self.labels), None, word, False, word == self.idle

    def advance(self, state, action, observation):
        base, counts, recent, previous, closed, clean = state
        word = self.reading(observation)
        base = super().advance(base, action, observation)
        if closed or previous == self.request:
            return base, counts, recent, word, True, clean
        if word in self.index:
            recent = self.index[word]
            counts = tuple(value+(rank == recent) for rank, value in enumerate(counts))
        elif self.labels and word not in (self.idle, self.request):
            clean = False
        return base, counts, recent, word, False, clean

    def action(self, state, remaining, abort=False):
        base, counts, recent, word, closed, clean = state
        if abort or closed or not clean:
            return self.reference.action(base[1], remaining, abort)
        if word != self.request:
            return self.command
        if self.decide is not None and sum(counts) >= MIN_READS:
            if self.history and max(counts) < STABILITY*sum(counts):
                return self.reference.action(base[1], remaining)
            label = counts.index(max(counts)) if self.history else recent
            if label is not None:
                action = self.decide(label)
                self.choice = label, action
                self.observed = sum(counts)
                return action
        return self.reference.action(base[1], remaining)


def landmarks(waves):
    idle, request = int(waves[0, 0]), int(waves[0, -1])
    if idle == request:
        return None
    for row in waves:
        if row[0] != idle or row[-1] != request or set(row) != {idle, request}:
            return None
        boundary = list(row).index(request)
        if boundary < MIN_READS or not (row[boundary:] == request).all():
            return None
    return idle, request


def catalogue(records, idle, request):
    contents = []
    for words in records:
        if request not in words:
            return (), 0.
        end = list(words).index(request)
        counts = Counter(int(word) for word in words[:end] if word != idle)
        if counts.total() < MIN_READS:
            return (), 0.
        contents.append(counts)
    labels = tuple(sorted(set().union(*(counts.keys() for counts in contents))))
    if len(labels) != 3:
        return (), 0.
    votes = [counts.most_common(1)[0][1]/counts.total() for counts in contents]
    return labels, min(votes)


def survey(trials, reference, capability):
    passive = evidence.gather(trials, reference, PASSIVE, 'asynchronous_reference')
    frame = landmarks(passive[0]) if passive is not None else None
    if frame is None:
        return None
    idle, request = frame
    commands = tuple(sorted(set(capability.allowed_commands) - set(passive[1].ravel()) - {reference.fallback}))
    if len(commands) != 3:
        return None
    support = []
    for command in commands:
        actor = SignalController(reference, request, idle, command)
        logs = evidence.gather(trials, actor, SURVEY, 'asynchronous_single_channel')
        if logs is None:
            return None
        labels, power = catalogue(logs[0][::2], idle, request)
        held, lower = catalogue(logs[0][1::2], idle, request)
        if labels and labels == held and min(power, lower) >= STABILITY:
            support.append((min(power, lower), command, labels))
    if not support:
        return None
    _, command, labels = max(support)
    return request, idle, command, labels, commands


def learn(trials, reference, frame, seed, history):
    if frame is None or trials.available() < FIT:
        return (), dict(goal='structure_unresolved', assignments=0)
    request, idle, command, labels, commands = frame
    table = defaultdict(list)
    random = Random(seed)

    def assign(label):
        smallest = min(len(table[label, action]) for action in commands)
        return random.choice([action for action in commands if len(table[label, action]) == smallest])

    actor = SignalController(reference, request, idle, command, labels=labels, decide=assign, history=history)
    policy = evidence.DeadlineController(actor)
    observed = []
    for _ in range(FIT):
        reset = trials.sample(policy, 'asynchronous_terminal_assignment')
        if reset is None:
            break
        if actor.choice is not None:
            table[actor.choice].append(reset[1]-trials.floor)
            observed.append(actor.observed)
    winner = []
    for label in range(len(labels)):
        if any(len(table[label, action]) < 2 for action in commands):
            break
        selected = max(commands, key=lambda action: mean(table[label, action]))
        if mean(table[label, selected]) <= 0.:
            break
        winner.append(selected)
    learned = len(winner) == len(labels) and trials.clean
    rules = (((TAG, 'persistent', (frame, tuple(winner), history)), ()),) if learned else ()
    return rules, dict(goal='candidate' if learned else 'unresolved_terminal_map', assignments=len(observed),
                       positive=sum(value > 0. for values in table.values() for value in values),
                       mean_readings=mean(observed) if observed else None)


def restore(reference, _horizon, rules, *, evidence=True):
    (tag, _, (frame, table, history)), _ = rules[0]
    if tag != TAG:
        raise ValueError('expected a persistent asynchronous signal policy')
    request, idle, command, labels, _ = frame
    actor = SignalController(reference, request, idle, command, labels=labels, decide=lambda index: table[index],
                             history=history, measured=evidence)
    return actor


def case(identity):
    law, draw = identity
    seed = f'disclosed-asynchronous-readouts:{draw}'
    results = []
    for name, history in (('latest_signal', False), ('persistent_votes', True)):
        world = design.Episodes(FAMILY, law, 0, f'{seed}:fit')
        try:
            cap, reference = world.pressure_capability(), design.reference(world)
            trials = Trials(world, cap, protected.FIT_BUDGET, world.baseline, lambda _: world.raw)
            with patch.object(world, 'discovery_scope', True):
                structure = survey(trials, reference, cap)
                source_charge = world.spent
                policy, fitted = learn(trials, reference, structure, seed, history)
            charge = world.spent
            if sum(receipt[2] for receipt in trials.receipts) != charge:
                raise ValueError('charge all protected signal acquisition')
        finally:
            world.close()
        declined, cost = None, 0
        if policy:
            with patch.object(protected, 'design', design):
                declined, cost, _ = protected.sentinel(FAMILY, law, seed, charge)

        def controller(*args, **kwargs):
            return evidence.DeadlineController(restore(*args, **kwargs))

        with patch.object(protected.audit, 'restore', controller):
            assessed = protected.audit.admit_and_assess(design, FAMILY, law, seed, policy if declined is None else (),
                                                         charge+cost)
        audit = assessed.pop('audit')
        assessed.pop('mode')
        results.append(dict(law=law, draw=draw, arm=name, source_charge=source_charge, structure=bool(structure),
                            sentinel=declined, admission=audit['status'], **fitted, **assessed))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    args = parser.parse_args()
    cases = product(design.regimes(FAMILY), range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(case, cases) for row in group])
