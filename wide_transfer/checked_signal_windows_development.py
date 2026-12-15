"""Select the observation window on shared protected terminal-action histories."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import asynchronous_signal_development as prior
from wide_transfer import validated_memory_window_development as prototype
from wide_transfer import variable_history_transfer_external as external


design, evidence, protected = prior.design, prior.evidence, prior.protected
FAMILIES = prior.FAMILY, external.tasks.TELEMETRY
TAG = 'validated_asynchronous_window'
WINDOWS, FIT, SCREEN = prototype.WINDOWS, 48, 32


def sequence(words, idle, request):
    if request not in words:
        return ()
    finish = list(words).index(request)
    return tuple(int(word) for word in words[:finish] if word != idle)


def stable_window(histories):
    choices = []
    for window in (7, 15, 31):
        votes = [Counter(history[-window:]).most_common(1)[0][1] / len(history[-window:]) for history in histories]
        choices.append(min(mean(votes[::2]), mean(votes[1::2])))
    return max(choices)


def channel_evidence(trials, reference, idle, request, command, count, stage):
    actor = prior.SignalController(reference, request, idle, command)
    observed = evidence.gather(trials, actor, count, stage)
    if observed is None:
        return None
    histories = [sequence(words, idle, request) for words in observed[0]]
    return assess_channel(histories)


def assess_channel(histories):
    if min(map(len, histories)) < prior.MIN_READS:
        return (), 0.
    first, second = (set().union(*histories[offset::2]) for offset in range(2))
    return (tuple(sorted(first)), stable_window(histories)) if first == second and len(first)==3 else ((), 0.)


def survey(trials, reference, capability, baseline=None):
    passive = baseline if baseline is not None else evidence.gather(trials, reference, prior.PASSIVE, 'asynchronous_reference')
    landmarks = prior.landmarks(passive[0]) if passive is not None else None
    if landmarks is None:
        return None
    idle, request = landmarks
    commands = tuple(sorted(set(capability.allowed_commands) - set(passive[1].ravel()) - {reference.fallback}))
    if len(commands) != 3:
        return None
    channels = []
    for command in commands:
        found = channel_evidence(trials, reference, idle, request, command, prior.SURVEY, 'window_channel')
        if found is None:
            return None
        labels, strength = found
        if labels and strength >= .75:
            channels.append((strength, command, labels))
    if not channels:
        return None
    _, command, labels = max(channels)
    return request, idle, command, labels, commands


def decision(counts, recent, window):
    if sum(counts) < prior.MIN_READS:
        return None
    if window:
        suffix = recent[-window:]
        counts = tuple(suffix.count(label) for label in range(len(counts)))
    concentration = max(counts)
    return counts.index(concentration) if concentration >= prior.STABILITY * sum(counts) else None


class WindowSignal(prior.SignalController):
    def __init__(self, reference, frame, window, table, *, measured):
        request, idle, command, labels, _ = frame
        super().__init__(reference, request, idle, command, labels=labels, measured=measured)
        self.window, self.select = window, table if callable(table) else table.__getitem__

    def start(self, observation):
        return super().start(observation), ()

    def advance(self, state, action, observation):
        context, recent = state
        previous = super().advance(context, action, observation)
        word, closed = previous[3:5]
        if not closed and word in self.index:
            recent = (*recent, self.index[word])[-WINDOWS[-1]:]
        return previous, recent

    def action(self, state, remaining, abort=False):
        (base, counts, _, word, closed, clean), recent = state
        if not (abort or closed or not clean):
            if word != self.request:
                return self.command
            label = decision(counts, recent, self.window)
            if label is not None:
                action = self.select(label)
                self.choice = label, action
                return action
        return self.reference.action(base[1], remaining, abort)


def log(trials, actor, count, frame, label):
    request, idle, _, labels, commands = frame
    records = []
    sampled = trials.gather(actor, count, label)
    for trajectory, raw in sampled:
        words, actions = evidence.path(trajectory)
        stream = sequence(words, idle, request)
        if len(stream) < prior.MIN_READS or set(stream) - set(labels):
            continue
        at = words.index(request)
        if at < len(actions) and actions[at] in commands:
            recent = tuple(labels.index(word) for word in stream)
            counts = tuple(recent.count(index) for index in range(len(labels)))
            features = tuple(decision(counts, recent, window) for window in WINDOWS)
            records.append((features, actions[at], raw - trials.floor))
    return records if len(sampled) == count else []


def select(logged, index, candidates):
    def gain(table):
        return sum(raw for labels, action, raw in logged if labels[index] is not None and table[labels[index]] == action)

    winner = max(candidates, key=gain)
    return winner, gain(winner)


def rules_for(frame, window, table):
    return (((TAG, window, (frame, tuple(table))), ()),)


def fit(trials, reference, frame, seed, *, paired_screen=False):
    if frame is None or trials.available() < FIT + SCREEN:
        return {}, {}, 0
    request, idle, channel, labels, commands = frame
    random = Random(seed)
    explorer = prior.SignalController(reference, request, idle, channel, labels=labels,
                                      decide=lambda _label: random.choice(commands), history=False)
    actor = evidence.DeadlineController(explorer)
    source = log(trials, actor, FIT, frame, 'window_assignment_fit')
    screening = log(trials, actor, SCREEN, frame, 'window_assignment_screen')
    if not trials.clean or len(source) < FIT // 2 or len(screening) < SCREEN // 2:
        return {}, {}, len(source)+len(screening)
    options = tuple(permutations(commands))
    candidates = [select(source, index, options)[0] for index in range(len(WINDOWS))]
    scores = [select(screening, index, (table,))[1] for index, table in enumerate(candidates)]
    chosen = max(range(len(scores)), key=scores.__getitem__)
    if paired_screen and chosen and scores[0] > 0.:
        for offset in range(2):
            fold = screening[offset::2]
            _, fixed = select(fold, 0, (candidates[0],))
            _, adaptive = select(fold, chosen, (candidates[chosen],))
            if adaptive <= fixed:
                chosen = 0
                break
    choices = dict(fixed=0, adaptive=chosen)
    plans = {arm:rules_for(frame, WINDOWS[index], candidates[index]) for arm, index in choices.items() if scores[index] > 0.}
    return plans, dict(zip(WINDOWS, scores, strict=True)), len(source)+len(screening)


def restore(reference, _horizon, plan, *, evidence=False):
    (tag, window, (frame, table)), _ = plan[0]
    if tag != TAG:
        raise ValueError('expected a validated history window')
    return prior.evidence.DeadlineController(WindowSignal(reference, frame, window, table, measured=evidence))


def compare(identity):
    family, law, draw = identity
    panel = design if family == prior.FAMILY else external
    seed = f'disclosed-shared-signal-window:{family}:{draw}'
    world = panel.Episodes(family, law, 0, f'{seed}:train')
    try:
        reference, capability = panel.reference(world), world.pressure_capability()
        trials = prior.Trials(world, capability, protected.FIT_BUDGET, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            frame = survey(trials, reference, capability)
            plans, _, count = fit(trials, reference, frame, seed)
        bill = world.spent
        if sum(receipt[2] for receipt in trials.receipts) != bill:
            raise ValueError('charge every sensor and terminal assignment observation')
    finally:
        world.close()
    pressure, expense = None, 0
    if plans:
        with patch.object(protected, 'design', panel):
            pressure, expense, _ = protected.sentinel(family, law, seed, bill)
    results = []
    for arm in ('fixed', 'adaptive'):
        plan = plans.get(arm, ())
        with patch.object(protected.audit, 'restore', restore):
            result = protected.audit.admit_and_assess(panel, family, law, seed, plan if pressure is None else (), bill + expense)
        audit = result.pop('audit')
        result.pop('mode')
        results.append(dict(family=family, law=law, draw=draw, arm=arm, nominated=bool(plan), readings=count,
                            frame=bool(frame), window=plan[0][0][1] if plan else None, pressure=pressure,
                            admission=audit['status'], **result))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(FAMILIES, design.regimes(prior.FAMILY), range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, cases) for row in batch])
