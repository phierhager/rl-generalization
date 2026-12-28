"""Test timing and completed silence as decision-relevant protected observations."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import calibrated_parity_binding_development as binding
from wide_transfer import commitment_slot_transfer_external as disclosed
from wide_transfer import separated_contextual_replies_development as prior
from wide_transfer.envelope_learner import DeadlineController


PANELS = {**prior.PANELS, disclosed.tasks.CENSORED: disclosed}
REFERENCE, PRIMARY = ARMS = 'receipt_symbol', 'delay_and_completed_silence'
PASSIVE, SURVEY, OMISSIONS, SPACING = 12, 8, 2, 6
FIT, ASSESS = (24, 48), 32


@dataclass(frozen=True)
class State:
    reference: tuple
    word: int
    offset: int | None
    replies: tuple
    complete: bool = True


class Reader(prior.prior.probe.TimedProbe):
    def __init__(self, reference, frame, commands, *, rng=None, layout=None, omit=None):
        super().__init__(reference, commands, 'censored-reply')
        self.anchor, self.request, self.passive = frame
        self.rng, self.layout, self.omit = rng, layout, omit
        self.clear = ((0, 0),) * len(commands)

    def start(self, observation):
        word = self.reading(observation)
        return State(super().start(observation), word, 0 if word == self.anchor else None, self.clear)

    def advance(self, state, action, observation):
        word = self.reading(observation)
        reference = super().advance(state.reference, action, observation)
        if word == self.anchor:
            return State(reference, word, 0, self.clear)
        if state.offset is None or state.word == self.request:
            return State(reference, word, None, self.clear)
        following = replace(state, reference=reference, word=word, offset=state.offset + 1)
        if word in self.passive:
            return following
        source, lag = divmod(state.offset, SPACING)
        if source >= len(self.commands) or following.replies[source][0]:
            return replace(following, complete=False)
        return replace(following, replies=(*state.replies[:source], (lag + 1, word), *state.replies[source + 1:]))

    def reports(self, state):
        if state.offset is None or state.word != self.request or not state.complete:
            return None
        return tuple(reply if state.offset >= SPACING * (index + 1) else (-1, 0)
                     for index, reply in enumerate(state.replies))

    def action(self, state, remaining, abort=False):
        if not abort and state.offset is not None:
            if state.word == self.request:
                if self.rng is not None:
                    return self.rng.choice(self.commands)
                observed = self.reports(state)
                if self.layout is not None and observed is not None:
                    source, mode, split, codebook, actions = self.layout
                    key = category(observed[source], mode, split)
                    if key in codebook:
                        return self.commands[actions[codebook.index(key)]]
            elif state.offset % SPACING == 0:
                source = state.offset // SPACING
                if source < len(self.commands) and source != self.omit:
                    return self.commands[source]
        return self.reference.action(state.reference[1], remaining, abort)


def category(report, mode, split):
    lag, symbol = report
    if lag < 0:
        return None
    if mode == REFERENCE:
        return symbol
    return 0 if lag == 0 else 1 + (lag > split)


def extract(reader, trial):
    states, commands = [], []
    context = reader.start(trial.observation)
    for _, action, outcome in trial.trace:
        if context.word == reader.request:
            obs = reader.reports(context)
            if obs is not None and action in reader.commands:
                states.append(obs)
                commands.append(reader.commands.index(action))
        context = reader.advance(context, action, outcome.observation)
    return states, commands


def silence(paths, frame, omit):
    anchor, request, passive = frame
    complete = 0
    for path in paths:
        began = None
        for index, value in enumerate(path):
            if value == anchor:
                began = index
            elif value == request:
                began = None
            elif began is not None:
                window, elapsed = divmod(index - began - 1, SPACING)
                if window == omit:
                    if value not in passive:
                        return False
                    complete += elapsed == SPACING - 1
    return complete >= OMISSIONS


def verify_sources(trials, reference, frame, commands):
    reader = Reader(reference, frame, commands)
    surveyed = trials.gather(DeadlineController(reader), SURVEY, 'censored_reply_survey')
    if len(surveyed) != SURVEY:
        return ()
    sources = set()
    for trial, _ in surveyed:
        state = reader.start(trial.observation)
        for _, action, outcome in trial.trace:
            reports = reader.reports(state)
            if reports is not None:
                sources.update(source for source, (lag, _) in enumerate(reports) if lag > 0)
            state = reader.advance(state, action, outcome.observation)
    for source in sorted(sources):
        omitted = Reader(reference, frame, commands, omit=source)
        paths = prior.prior.probe.gather(trials, omitted, OMISSIONS, 'censored_reply_source_omission')
        if paths is None or not silence(paths[0], frame, source):
            return ()
    return tuple(sorted(sources))


def integrate(episodes, choice, source, mode, split, codebook):
    matrix = np.zeros((len(episodes), 2 * len(codebook)))
    for reset, (reports, actions) in enumerate(zip(episodes, choice, strict=True)):
        for response, action in zip(reports, actions, strict=True):
            key = category(response[source], mode, split)
            if key in codebook:
                pos = 2 * codebook.index(key)
                matrix[reset, pos:pos + 2] += ((action == 0) - 1/3, (action == 1) - 1/3)
    return matrix


def select(episodes, choice, payout, sources, modes):
    result = {}
    y = np.asarray(payout)
    for mode in modes:
        ranks = []
        for source, split in product(sources, range(1, SPACING) if mode == PRIMARY else (1,)):
            keys = {category(response[source], mode, split) for reset in episodes for response in reset}
            keys.discard(None)
            if not 2 <= len(keys) <= 6:
                continue
            codebook = tuple(sorted(keys))
            design = integrate(episodes, choice, source, mode, split, codebook)
            squared = []
            for fold in (0,1):
                beta, intercept = binding.regress(design[fold::2], y[fold::2])
                squared.extend((design[1 - fold::2] @ beta + intercept - y[1 - fold::2]) ** 2)
            effect, _ = binding.regress(design, y)
            fitted = np.column_stack((effect.reshape(-1, 2), np.zeros(len(codebook))))
            commands = tuple(map(int, fitted.argmax(axis=1)))
            ranks.append((mean(squared), source, split, codebook, commands))
        if ranks:
            _, source, split, codebook, commands = min(ranks)
            result[mode] = source, mode, split, codebook, commands
    return result


def commands_from(passive, reference, capability):
    return tuple(sorted(set(capability.allowed_commands) - set(passive[1].ravel()) - {reference.fallback}))


def fitting_data(trials, reference, frame, commands, sources, seed, fits, modes):
    actor = Reader(reference, frame, commands, rng=Random(f'{seed}:randomized_commitments'))
    episodes, choice, payout = [], [], []
    for reset in range(1, max(fits) + 1):
        observed = trials.sample(DeadlineController(actor), 'randomized_censored_reply_commitments')
        if observed is None:
            return
        trial, value = observed
        replies, actions = extract(actor, trial)
        if replies:
            episodes.append(replies)
            choice.append(actions)
            payout.append((value - trials.floor) / (1 - trials.floor))
        if reset in fits and len(episodes) >= 12:
            yield reset, len(episodes), select(episodes, choice, payout, sources, modes)


def assess(design, family, law, seed, frame, commands, layout):
    world, reference, trial = prior.prior.scoped_trials(design, family, law, f'{seed}:assessment', ASSESS)
    try:
        with patch.object(world, 'discovery_scope', True):
            tested = trial.gather(DeadlineController(Reader(reference, frame, commands, layout=layout)), ASSESS,
                                  'independent_censored_reply_assessment')
        width = design.ceiling(family, law) - world.baseline
        return mean((value - world.baseline) / width for _, value in tested) if len(tested) == ASSESS else 0.
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design, seed = PANELS[family], f'disclosed-censored-reply-binding:{draw}'
    results = []
    world, reference, trials = prior.prior.scoped_trials(
        design, family, law, f'{seed}:discovery', PASSIVE + SURVEY + 3 * OMISSIONS + max(FIT))
    row = dict(family=family, law=law, draw=draw)
    try:
        with patch.object(world, 'discovery_scope', True):
            passive = prior.prior.probe.gather(trials, reference, PASSIVE, 'censored_reply_reference')
            frame = prior.prior.cadence.boundaries(passive[0]) if passive else None
            if frame is None:
                return [dict(row, stage='unresolved_frame')]
            commands = commands_from(passive, reference, world.pressure_capability())
            if len(commands) != 3:
                return [dict(row, stage='unresolved_commands')]
            sources = verify_sources(trials, reference, frame, commands)
            if not sources:
                return [dict(row, stage='unverified_source')]
            for reset, _, layouts in fitting_data(trials, reference, frame, commands, sources, seed, FIT, ARMS):
                for arm, layout in layouts.items():
                    gain = assess(design, family, law, seed, frame, commands, layout)
                    results.append(dict(row, stage='offered', fit=reset, arm=arm, source=layout[0],
                                        split=layout[2], gain=gain, charge=world.spent))
    finally:
        world.close()
    return results or [dict(row, stage='insufficient_binding')]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--families', nargs='+', default=(disclosed.tasks.CENSORED, prior.parity.tasks.REPORTS))
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(args.families, prior.prior.LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for results in pool.map(compare, cases) for row in results])
