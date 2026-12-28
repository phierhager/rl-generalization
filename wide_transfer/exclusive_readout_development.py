"""Check whether action-conditioned replies identify one latent decision per window."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_return_map_development as live
from wide_transfer import recurring_window_cadence_development as cadence
from wide_transfer import return_map_transfer_external as disclosed


probe, control = cadence.evidence, live.maps.evidence
GROUP = disclosed.tasks.GROUP
FAMILIES = GROUP, disclosed.tasks.STACK, live.recent.tasks.WAVE, live.BEACON
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
PASSIVE, SURVEY, SCREEN, CHECK, ASSESS = 8, 16, 3, 5, 32
CONSISTENCY, POLARITY_GAP, CHECK_GAIN = .80, .12, .10


class Reader(probe.TimedProbe):
    def __init__(self, reference, frame, commands, polarity=(), binding=(), *, accumulate=True):
        super().__init__(reference, commands, 'exclusive-sensing')
        self.anchor, self.request, self.passive = frame
        self.tally = len(commands)*(0,)
        self.polarity = dict(zip(commands, polarity))
        self.binding = binding
        self.accumulate = accumulate

    def start(self, observation):
        word = self.reading(observation)
        return super().start(observation), word, 0 if word == self.anchor else None, self.tally

    def advance(self, state, action, observation):
        prior, previous, offset, tally = state
        word = self.reading(observation)
        context = super().advance(prior, action, observation)
        if word == self.anchor:
            return context, word, 0, self.tally
        if offset is None or previous == self.request:
            return context, word, None, self.tally
        if self.binding and action in self.polarity and word not in self.passive:
            totals = list(tally if self.accumulate else self.tally)
            totals[self.commands.index(action)] += 1 if word == self.polarity[action] else -1
            tally = tuple(totals)
        return context, word, offset+1, tally

    def action(self, state, remaining, abort=False):
        context, word, offset, tally = state
        if not abort and offset is not None:
            if word != self.request:
                return self.commands[offset % len(self.commands)]
            if self.binding and max(tally) > 0 and tally.count(max(tally)) == 1:
                return self.binding[tally.index(max(tally))]
        return self.reference.action(context[1], remaining, abort)


def scoped_trials(design, family, law, seed, count):
    world = design.Episodes(family, law, 0, seed)
    return world, design.reference(world), control.Trials(world, world.pressure_capability(),
                                                           count*(world.interface.horizon+1),
                                                           world.baseline, lambda _: world.raw)


def windows(paths, frame, commands):
    start, request, passive = frame
    words, actions = paths
    episodes = []
    for readings, issued in zip(words, actions, strict=True):
        grouped, current = [], None
        for index, word in enumerate(readings):
            if word == start:
                current = {command: Counter() for command in commands}
            elif current is not None and word == request:
                grouped.append(current)
                current = None
            elif current is not None and index and word not in passive and issued[index-1] in current:
                current[issued[index-1]][int(word)] += 1
        episodes.append(grouped)
    return episodes


def fit_polarity(grouped, commands):
    folds = tuple([group for episode in grouped[offset::2] for group in episode] for offset in range(2))
    if any(len(fold) < 20 for fold in folds):
        return (), None, None
    if any(sum(row[command].values()) < 2 for fold in folds for row in fold for command in commands):
        return (), None, None
    alphabets = [tuple(tuple(sorted({word for row in fold for word in row[command]})) for command in commands)
                 for fold in folds]
    if alphabets[0] != alphabets[1] or any(len(values) != 2 for values in alphabets[0]):
        return (), None, None

    def score(row, chosen):
        signs = [2*row[command][label] > sum(row[command].values()) for command, label in zip(commands, chosen, strict=True)]
        return sum(signs) == 1

    def ranked(fold):
        return sorted((mean(score(row, chosen) for row in fold), chosen) for chosen in product(*alphabets[0]))

    first, second = map(ranked, folds)
    probability = min(first[-1][0], second[-1][0])
    gap = min(first[-1][0]-first[-2][0], second[-1][0]-second[-2][0])
    unique = first[-1][1] == second[-1][1] and probability >= CONSISTENCY and gap >= POLARITY_GAP
    return (first[-1][1] if unique else ()), probability, gap


def learn(design, family, law, seed):
    world, reference, trials = scoped_trials(design, family, law, f'{seed}:sensing', PASSIVE+SURVEY)
    try:
        with patch.object(world, 'discovery_scope', True):
            history = probe.gather(trials, reference, PASSIVE, 'exclusive_reference_frame')
            frame = cadence.boundaries(history[0]) if history is not None else None
            if frame is None:
                return (), (), (), dict(frame=False, sensing_charge=world.spent)
            commands = tuple(sorted(set(world.pressure_capability().allowed_commands)
                                    - set(history[1].ravel()) - {reference.fallback}))
            if not 3 <= len(commands) <= 4:
                return frame, (), (), dict(frame=True, commands=len(commands), sensing_charge=world.spent)
            observed = probe.gather(trials, Reader(reference, frame, commands), SURVEY, 'exclusive_sensing')
        groups = windows(observed, frame, commands) if observed is not None else ()
        polarity, consistency, gap = fit_polarity(groups, commands)
        return frame, commands, polarity, dict(frame=True, commands=len(commands), consistency=consistency,
                                               polarity_gap=gap, sensing_charge=world.spent)
    finally:
        world.close()


def bind(design, family, law, seed, frame, commands, polarity, *, accumulate):
    pairs = tuple(permutations(commands))
    world, reference, trials = scoped_trials(design, family, law, f'{seed}:bind', len(pairs)*SCREEN+CHECK)
    try:
        ranking = []
        with patch.object(world, 'discovery_scope', True):
            for binding in pairs:
                actor = Reader(reference, frame, commands, polarity, binding, accumulate=accumulate)
                sample = trials.gather(live.simple.DeadlineController(actor), SCREEN, 'exclusive_binding_screen')
                if len(sample) != SCREEN:
                    break
                ranking.append((mean(raw for _, raw in sample), binding))
            if len(ranking) != len(pairs):
                return (), world.spent
            _, selected = max(ranking)
            actor = Reader(reference, frame, commands, polarity, selected, accumulate=accumulate)
            check = trials.gather(live.simple.DeadlineController(actor), CHECK, 'exclusive_binding_check')
            if len(check) != CHECK or mean(raw for _, raw in check)-trials.floor < CHECK_GAIN*(1.-trials.floor):
                selected = ()
        return selected, world.spent
    finally:
        world.close()


def assess(design, family, law, seed, frame, commands, polarity, binding, *, accumulate):
    world, reference, trials = scoped_trials(design, family, law, f'{seed}:assessment', ASSESS)
    try:
        actor = Reader(reference, frame, commands, polarity, binding, accumulate=accumulate)
        with patch.object(world, 'discovery_scope', True):
            records = trials.gather(live.simple.DeadlineController(actor), ASSESS, 'exclusive_fresh_assessment')
        if len(records) != ASSESS:
            raise ValueError('a proposed binding needs its complete protected assessment')
        return (mean(raw for _, raw in records)-world.baseline)/(design.ceiling(family, law)-world.baseline)
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    if family in disclosed.NOMINATIONS:
        design = disclosed
    elif family in live.recent.NOMINATIONS:
        design = live.recent
    else:
        design = live.simple.disclosed.panel(family)
    seed = f'disclosed-exclusive-replies:{family}:{draw}'
    frame, commands, polarity, diagnostic = learn(design, family, law, seed)
    rows = []
    for arm, accumulate in (('latest_reply', False), ('accumulated_replies', True)):
        selected, charge = bind(design, family, law, seed, frame, commands, polarity,
                                accumulate=accumulate) if polarity else ((), 0)
        gain = assess(design, family, law, seed, frame, commands, polarity, selected,
                      accumulate=accumulate) if selected else 0.
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, polarity=bool(polarity),
                         binding=bool(selected), gain=gain, binding_charge=charge, **diagnostic))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(FAMILIES, LAWS, range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
