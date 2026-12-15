"""Test reset-conditioned terminal decisions with spaced, attributed public replies."""

import argparse
from collections import Counter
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
from wide_transfer import exclusive_readout_development as prior
from wide_transfer import joint_reply_transfer_external as parity
from wide_transfer import reply_pattern_development as patterns
from wide_transfer.envelope_learner import DeadlineController


PANELS = {parity.tasks.REPORTS: parity, **patterns.PANELS}
FAMILIES = (parity.tasks.REPORTS, patterns.CHANNEL, patterns.concurrent.tasks.FAULTS)
PASSIVE, SURVEY, OMISSIONS, ASSESS, SPACING = 12, 8, 2, 24, 3
FITS = 24, 32, 64


@dataclass(frozen=True)
class Context:
    reference: tuple
    word: int
    root: int
    offset: int | None
    producer: int | None
    tallies: tuple
    clean: bool = True
    receipt: tuple | None = None


class Reader(prior.probe.TimedProbe):
    def __init__(self, reference, frame, commands, roots, labels=None, *, rng=None, layout=None, omit=None):
        super().__init__(reference, commands, 'separated-reply-reader')
        self.start_word, self.request, self.passive = frame
        self.roots, self.labels, self.rng, self.layout = roots, labels, rng, layout
        self.sources = {command: i for i, command in enumerate(commands)}
        self.empty = (0,) * len(commands)
        self.omit = omit

    def start(self, observation):
        word = self.reading(observation)
        return Context(super().start(observation), word, word, 0 if word == self.start_word else None,
                       None, self.empty)

    def advance(self, state, action, observation):
        context = super().advance(state.reference, action, observation)
        word = self.reading(observation)
        if word == self.start_word:
            return Context(context, word, state.root, 0, None, self.empty)
        if state.offset is None or state.word == self.request:
            return Context(context, word, state.root, None, None, self.empty)
        producer = self.sources.get(action, state.producer)
        advanced = replace(state, reference=context, word=word, offset=state.offset+1, producer=producer, receipt=None)
        if word in self.passive:
            return advanced
        if producer is None:
            return replace(advanced, clean=False)
        receipt = (producer, word)
        if self.labels is None:
            return replace(advanced, receipt=receipt)
        alphabet = self.labels[producer]
        if word not in alphabet:
            return replace(advanced, clean=False, receipt=receipt)
        counts = list(state.tallies)
        counts[producer] += 1 if word == alphabet[1] else -1
        return replace(advanced, tallies=tuple(counts), receipt=receipt)

    def features(self, state):
        if state.word != self.request or state.offset is None or not state.clean or state.root not in self.roots:
            return None
        if not all(state.tallies):
            return None
        return (self.roots.index(state.root), *(int(d > 0) for d in state.tallies))

    def action(self, state, remaining, abort=False):
        if not abort and state.offset is not None:
            if state.word == self.request:
                if self.rng is not None:
                    return self.rng.choice(self.commands)
                if self.layout is not None:
                    vector = self.features(state)
                    if vector is not None:
                        fields, decisions = self.layout
                        key = sum(vector[field] * 2**i for i, field in enumerate(fields))
                        return self.commands[int(decisions[key])]
            elif state.offset % SPACING == 0:
                proposal = self.commands[(state.offset//SPACING) % len(self.commands)]
                if proposal != self.omit:
                    return proposal
        return self.reference.action(state.reference[1], remaining, abort)


def source_columns(reader, record):
    trial, _ = record
    context = reader.start(trial.observation)
    counts = [Counter() for _ in reader.commands]
    preceding = [Counter() for _ in reader.commands]
    for _, issued, outcome in trial.trace:
        context = reader.advance(context, issued, outcome.observation)
        if context.receipt is not None:
            origin, word = context.receipt
            counts[origin][word] += 1
            if issued in reader.sources:
                preceding[reader.sources[issued]][word] += 1
    return counts, preceding


def consistent_alphabet(entries, columns):
    folds = []
    for fold in (entries[::2], entries[1::2]):
        totals = tuple(sum((entry[column] for entry in fold), Counter()) for column in range(columns))
        if any(len(counts) != 2 or min(counts.values()) < 2 for counts in totals):
            return None
        folds.append(tuple(tuple(sorted(counts)) for counts in totals))
    return folds[0] if folds[0] == folds[1] else None


def silent_when_omitted(paths, frame, columns, omitted):
    start, request, passive = frame
    eligible = 0
    for words in paths:
        anchor = None
        for now, word in enumerate(words):
            if word == start:
                anchor = now
            elif word == request:
                anchor = None
            elif anchor is not None:
                interval = (now-anchor-1) // SPACING
                if interval % columns == omitted:
                    eligible += 1
                    if word not in passive:
                        return False
    return eligible >= 4


def verified_source(trials, reference, frame, commands, roots):
    for index, command in enumerate(commands):
        actor = Reader(reference, frame, commands, roots, omit=command)
        records = prior.probe.gather(trials, actor, OMISSIONS, 'separated_reply_omission')
        if records is None or not silent_when_omitted(records[0], frame, len(commands), index):
            return False
    return True


def read_commitments(reader, trial):
    current = reader.start(trial.observation)
    data, actions = [], []
    for _, action, outcome in trial.trace:
        if current.word == reader.request:
            vector = reader.features(current)
            if vector is None or action not in reader.sources:
                return (), ()
            data.append(vector)
            actions.append(reader.sources[action])
        current = reader.advance(current, action, outcome.observation)
    return data, actions


def acquire(trials, reference, capability, passive):
    frame = prior.cadence.boundaries(passive[0]) if passive else None
    if frame is None:
        return None, dict(stage='no_frame')
    commands = tuple(sorted(set(capability.allowed_commands) - set(passive[1].ravel()) - {reference.fallback}))
    roots = tuple(sorted(set(int(w) for w in passive[0][:, 0])))
    if len(commands) != 3 or len(roots) > 2:
        return None, dict(stage='unsupported_context', contexts=len(roots))
    frames = {sum(word == frame[1] for word in row) for row in passive[0]}
    if len(frames) != 1:
        return None, dict(stage='variable_frame_count', contexts=len(roots))
    expected, = frames
    if trials.available() < SURVEY+len(commands)*OMISSIONS:
        return None, dict(stage='acquisition_budget', contexts=len(roots))
    reader = Reader(reference, frame, commands, roots)
    records = trials.gather(DeadlineController(reader), SURVEY, 'spaced_reply_survey')
    if len(records) != SURVEY:
        return None, dict(stage='invalid_survey')
    spaced, immediate = zip(*(source_columns(reader, record) for record in records), strict=True)
    labels = consistent_alphabet(spaced, len(commands))
    same_tick = consistent_alphabet(immediate, len(commands)) is not None
    diagnostics = dict(contexts=len(roots), immediate_alphabet=same_tick, separated_alphabet=labels is not None)
    if labels is None:
        return None, dict(diagnostics, stage='unresolved_alphabet')
    if not verified_source(trials, reference, frame, commands, roots):
        return None, dict(diagnostics, stage='unverified_source_omission')
    return (frame, commands, roots, labels, expected), diagnostics


def fitting_data(trials, reference, spec, seed, limits):
    frame, commands, roots, labels, expected = spec
    reader = Reader(reference, frame, commands, roots, labels, rng=Random(f'{seed}:commitments'))
    histories, actions, payoffs = [], [], []
    for reset in range(1, max(limits)+1):
        result = trials.sample(DeadlineController(reader), 'separated_randomized_commitment')
        if result is None:
            break
        trial, payoff = result
        frames, decisions = read_commitments(reader, trial)
        if len(frames) == expected:
            histories.append(frames)
            actions.append(decisions)
            payoffs.append((payoff-trials.floor)/(1-trials.floor))
        if reset in limits and len(histories) >= 12:
            yield reset, len(histories), binding.fit(np.asarray(histories), np.asarray(actions), np.asarray(payoffs))


def assess(design, family, law, seed, frame, commands, roots, labels, layout):
    world, reference, trials = prior.scoped_trials(design, family, law, f'{seed}:assessment', ASSESS)
    try:
        actor = DeadlineController(Reader(reference, frame, commands, roots, labels, layout=layout))
        with patch.object(world, 'discovery_scope', True):
            checked = trials.gather(actor, ASSESS, 'independent_contextual_reply_policy')
        width = design.ceiling(family, law)-world.baseline
        gain = mean((value-world.baseline)/width for _, value in checked) if len(checked) == ASSESS else 0.
        return gain, not trials.clean
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design, seed = PANELS[family], f'disclosed-separated-contextual-responders:{draw}'
    world, reference, trials = prior.scoped_trials(design, family, law, f'{seed}:fit', PASSIVE+SURVEY+3*OMISSIONS+max(FITS))
    summary, results = dict(family=family, law=law, draw=draw), []
    try:
        with patch.object(world, 'discovery_scope', True):
            passive = prior.probe.gather(trials, reference, PASSIVE, 'separated_reply_reference')
            spec, diagnostics = acquire(trials, reference, world.pressure_capability(), passive)
            summary.update(diagnostics)
            if spec is None:
                return [summary]
            frame, commands, roots, labels, _ = spec
            for reset, usable, candidates in fitting_data(trials, reference, spec, seed, FITS):
                for arm, layout in candidates.items():
                    gain, failed = assess(design, family, law, seed, frame, commands, roots, labels, layout)
                    results.append(dict(summary, stage='complete', arm=arm, fit_resets=reset, usable=usable,
                                        gain=gain, failed_assessment=failed, fields=''.join(map(str, layout[0])),
                                        charge=world.spent))
    finally:
        world.close()
    return results or [dict(summary, stage='insufficient_fit', clean=trials.clean)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--families', nargs='+', default=FAMILIES)
    cli.add_argument('--laws', nargs='+', default=prior.LAWS)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(args.families, args.laws, range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for results in pool.map(compare, cases) for row in results])
