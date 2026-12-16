"""Learn terminal decisions for overlapping response patterns on disclosed tasks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_priority_transfer_external as concurrent
from wide_transfer import exclusive_readout_development as exclusive
from wide_transfer import return_map_transfer_external as disclosed
from wide_transfer import return_probe_structure_external as later
from wide_transfer.envelope_learner import DeadlineController


CHANNEL = next(family for family, law in later.NOMINATIONS.items() if law == 'observation')
PANELS = {exclusive.GROUP: disclosed, CHANNEL: later,
          concurrent.tasks.FAULTS: concurrent, disclosed.tasks.STACK: disclosed}
OLD, STRICT, OTHER, FULL = ARMS = 'existing_reader', 'exclusive_only', 'additional_category', 'full_pattern'
NAMESPACE = 'disclosed-reply-pattern-decisions'
FIT, SCREEN, ASSESS, MIN_SUPPORT = 48, 8, 32, 2


def agree_labels(grouped, commands):
    folds = []
    for offset in range(2):
        pooled = {command: Counter() for command in commands}
        for episode in grouped[offset::2]:
            for window in episode:
                for command in commands:
                    pooled[command].update(window[command])
        if any(len(counts) != 2 or min(counts.values()) < MIN_SUPPORT for counts in pooled.values()):
            return ()
        folds.append(tuple(tuple(sorted(counts)) for counts in pooled.values()))
    return folds[0] if folds[0] == folds[1] else ()


def discover(design, family, law, seed):
    outcomes = []
    original = exclusive.fit_polarity

    def capture(grouped, commands):
        outcomes.append(agree_labels(grouped, commands))
        return original(grouped, commands)

    with patch.object(exclusive, 'fit_polarity', capture):
        frame, commands, polarity, diagnostics = exclusive.learn(design, family, law, seed)
    labels = outcomes[0] if outcomes else ()
    return frame, commands, polarity, labels, diagnostics['sensing_charge']


def category(bits, mode, polarity):
    if mode == FULL:
        return bits
    active = [index for index, (bit, flip) in enumerate(zip(bits, polarity, strict=True)) if bit ^ flip]
    if len(active) == 1:
        return active[0]
    return -1 if mode == OTHER else None


class PatternReader(exclusive.Reader):
    def __init__(self, reference, frame, commands, labels, layout=(), assignments=()):
        super().__init__(reference, frame, commands, tuple(pair[1] for pair in labels), commands)
        self.layout, self.assignments = layout, assignments

    def context_bits(self, state):
        _, word, offset, tally = state
        if offset is not None and word == self.request and all(tally):
            return tuple(int(score > 0) for score in tally)
        return None

    def action(self, state, remaining, abort=False):
        context, word, offset, _ = state
        if abort or offset is None or word != self.request:
            return super().action(state, remaining, abort)
        if self.assignments:
            return self.assignments[remaining]
        bits = self.context_bits(state)
        if self.layout and bits is not None:
            mode, polarity, table = self.layout
            action = table.get(category(bits, mode, polarity))
            if action is not None:
                return action
        return self.reference.action(context[1], remaining)


def observations(actor, trial, value):
    state = actor.start(trial.observation)
    for _, action, result in trial.trace:
        bits = actor.context_bits(state)
        if bits is not None and action in actor.commands:
            yield bits, action, value
        state = actor.advance(state, action, result.observation)


def collect_returns(trials, reference, seed, frame, commands, labels):
    rng = Random(f'{seed}:commit-assignments')
    folds = [], []
    for repeat in range(FIT):
        assignments = tuple(rng.choice(commands) for _ in range(trials.span))
        actor = PatternReader(reference, frame, commands, labels, assignments=assignments)
        result = trials.sample(DeadlineController(actor), 'protected_random_reply_commitment')
        if result is None:
            return ()
        trial, raw = result
        folds[repeat % 2].extend(observations(actor, trial, raw - trials.floor))
    return folds


def random_returns(design, family, law, seed, frame, commands, labels):
    world, reference, trials = exclusive.scoped_trials(design, family, law, f'{seed}:fit-return', FIT)
    try:
        with patch.object(world, 'discovery_scope', True):
            folds = collect_returns(trials, reference, seed, frame, commands, labels)
        return folds, world.spent
    finally:
        world.close()


def fit_layout(records, mode, polarity):
    gathered = defaultdict(lambda: defaultdict(list))
    for bits, action, payoff in records:
        key = category(bits, mode, polarity)
        if key is not None:
            gathered[key][action].append(payoff)
    table = {}
    for key, values in gathered.items():
        supported = [(mean(seen), command) for command, seen in values.items() if len(seen) >= MIN_SUPPORT]
        if len(supported) >= 2:
            table[key] = max(supported)[1]
    return mode, polarity, table


def score_layout(layout, validation, command_count):
    mode, polarity, table = layout
    contributions = []
    for bits, action, payoff in validation:
        proposed = table.get(category(bits, mode, polarity))
        contributions.append(0. if proposed is None else payoff * (command_count * (action == proposed) - 1))
    return mean(contributions) if contributions else 0.


def propose(folds, commands, labels, verified_polarity):
    fixed_polarity = tuple(word != pair[1] for word, pair in zip(verified_polarity, labels))
    options = {STRICT: (fixed_polarity,) if verified_polarity else (),
               OTHER: tuple(product((0, 1), repeat=len(commands))), FULL: ((),)}
    proposals = {}
    for mode, polarities in options.items():
        tested = [(mean(score_layout(fit_layout(train, mode, polarity), valid, len(commands))
                        for train, valid in (folds, folds[::-1])), polarity) for polarity in polarities]
        if tested:
            _, chosen = max(tested)
            layout = fit_layout(chain.from_iterable(folds), mode, chosen)
            if layout[2]:
                proposals[mode] = layout
    return proposals


def assess(design, family, law, seed, frame, commands, labels, layout, count, *, screen=False):
    stage = 'protected-screen' if screen else 'assessment'
    world, reference, trials = exclusive.scoped_trials(design, family, law, f'{seed}:{stage}', count)
    try:
        actor = PatternReader(reference, frame, commands, labels, layout) if layout else reference
        with patch.object(world, 'discovery_scope', True):
            records = trials.gather(DeadlineController(actor), count, stage)
        if len(records) != count:
            raise ValueError('the disclosed arm needs every authenticated validation reset')
        return (mean(raw for _, raw in records) - world.baseline) / (design.ceiling(family, law) - world.baseline), world.spent
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design = PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    frame, commands, polarity, labels, discovery = discover(design, family, law, seed)
    folds, fitting = random_returns(design, family, law, seed, frame, commands, labels) if labels else ((), 0)
    layouts = propose(folds, commands, labels, polarity) if folds else {}
    base_binding, charged = (exclusive.bind(design, family, law, f'{seed}:existing', frame, commands, polarity,
                                            accumulate=True) if polarity else ((), 0))
    old = exclusive.assess(design, family, law, seed, frame, commands, polarity, base_binding,
                           accumulate=True) if base_binding else 0.
    common = dict(family=family, law=law, draw=draw, checked_alphabet=bool(labels), validated_exclusivity=bool(polarity),
                  discovery_charge=discovery, contexts=len({bits for fold in folds for bits, _, _ in fold}))
    rows = [dict(common, arm=OLD, gain=old, proposed=bool(base_binding), admitted=bool(base_binding),
                 fit_charge=charged, screen_charge=0)]
    for arm in ARMS[1:]:
        candidate = layouts.get(arm)
        margin, screen_charge = assess(design, family, law, seed, frame, commands, labels, candidate,
                                       SCREEN, screen=True) if candidate else (0., 0)
        accepted = margin >= .10
        gain, _ = assess(design, family, law, seed, frame, commands, labels, candidate, ASSESS) if accepted else (0., 0)
        rows.append(dict(common, arm=arm, gain=gain, proposed=bool(candidate), admitted=accepted,
                         fit_charge=fitting, screen_charge=screen_charge))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(PANELS, exclusive.LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
