"""Discover joint delayed readouts from protected public histories."""

from dataclasses import dataclass
from functools import cache
from itertools import permutations, product
from random import Random

import numpy as np

from wide_transfer import evidence_selected_control as evidence
from wide_transfer.envelope_learner import DeadlineController


REFERENCE_RESETS, SURVEY_RESETS = 12, 24
FIT_RESETS, CHECK_RESETS = 20, 12
MAX_LAG = 3
ALPHABET = tuple(range(3))
WORDS = tuple(product(ALPHABET, repeat=4))


@dataclass(frozen=True)
class Reply:
    phases: tuple
    query: int
    command: int


@dataclass(frozen=True)
class Frame:
    period: int
    observed: tuple
    replies: tuple
    request: int


class TimedProbe:
    guards, table = {}, {}

    def __init__(self, reference, commands, seed, frame=None, *, evidence=True):
        self.reference, self.commands, self.fallback = reference, commands, reference.fallback
        self.frame, self.representation = frame, self
        self.random = Random(seed)
        self.queries = {reply.query: reply.command for reply in frame.replies} if frame else {}
        self.evidence = evidence

    def reading(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        return 0, self.reference.representation.start(self.reading(observation))

    def advance(self, state, action, observation):
        age, original = state
        return age + 1, self.reference.representation.advance(original, action, self.reading(observation))

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        if self.frame is None:
            return self.random.choice(self.commands)
        age, original = state
        phase = age % self.frame.period
        if phase in self.queries:
            return self.queries[phase]
        return self.reference.action(original, remaining)


def path(trial):
    words, actions = evidence.words_and_commands(trial, include_terminal=True)
    return words[:-1], actions[:-1]


def gather(trials, actor, count, stage):
    records = trials.gather(DeadlineController(actor), count, stage)
    limbs = [path(trial) for trial, _ in records]
    if len(limbs) != count or len({len(words) for words, _ in limbs}) != 1:
        return None
    if any(type(word) is not int for words, _ in limbs for word in words):
        return None
    return tuple(map(np.asarray, zip(*limbs, strict=True)))


def period_of_anchor(waves):
    visits = np.flatnonzero(np.all(waves == waves[:, :1], axis=0))
    if len(visits) < 3 or len(set(np.diff(visits))) != 1:
        return None
    period = int(visits[1] - visits[0])
    return period if period >= 4 and np.array_equal(visits, np.arange(0, waves.shape[1], period)) else None


def blocks(words, period):
    length = words.shape[1] // period * period
    return words[:, :length].reshape(words.shape[0], -1, period)


def novel(words, observed):
    return np.stack([~np.isin(words[..., step], baseline) for step, baseline in enumerate(observed)], axis=-1)


def contiguous(phases):
    groups = []
    for phase in phases:
        if not groups or groups[-1][-1] != phase - 1:
            groups.append([])
        groups[-1].append(int(phase))
    return tuple(map(tuple, groups))


def response(events, action, command):
    chosen = action == command
    if min(np.count_nonzero(chosen), np.count_nonzero(~chosen)) < 4:
        return 0., 1.
    return float(events[chosen].mean()), float(events[~chosen].mean())


def identify(reference, randomized, commands, *, aggregate=True):
    train, held = slice(None, None, 2), slice(1, None, 2)
    period = period_of_anchor(reference[train])
    if period is None or period_of_anchor(reference[held]) != period:
        return None
    reference_cycles = blocks(reference, period)
    observed = tuple(tuple(map(int, np.unique(reference_cycles[train, ..., phase]))) for phase in range(period))
    if novel(reference_cycles[held], observed).any():
        return None
    words, actions = randomized
    if period_of_anchor(words) != period:
        return None
    active = novel(blocks(words, period), observed)
    actions = np.pad(actions, ((0, 0), (0, words.shape[1] - actions.shape[1])), constant_values=-1)
    assigned = blocks(actions, period)
    if aggregate:
        recurrent = np.flatnonzero(active[train].sum(axis=(0, 1)) >= 2)
        groups = tuple(group for group in contiguous(recurrent)
                       if active[train][..., list(group)].any(axis=-1).mean() >= .08)
    else:
        groups = contiguous(np.flatnonzero(active[train].mean(axis=(0, 1)) >= .08))
    if len(groups) < 2:
        return None
    replies = []
    for phases in groups:
        events = active[..., list(phases)].any(axis=-1)
        effects = []
        for phase, command in product(range(max(0, phases[0] - MAX_LAG), phases[0]), commands):
            on, off = response(events[train], assigned[train, ..., phase], command)
            effects.append((on - off, phase, command))
        if not effects:
            return None
        _, query, command = max(effects)
        if any(on < .85 or off > .15 for on, off in
               (response(events[fold], assigned[fold, ..., query], command) for fold in (train, held))):
            return None
        replies.append(Reply(phases, query, int(command)))
    requests = [phase for phase in range(groups[-1][-1] + 1, period) if len(observed[phase]) > 1]
    if len(requests) != 1 or len({reply.query for reply in replies}) != len(replies):
        return None
    return Frame(period, observed, tuple(replies), requests[0])


def read_frame(words, frame):
    waves = blocks(words, frame.period)
    if period_of_anchor(words) != frame.period:
        return None
    active = novel(waves, frame.observed)
    slots = []
    for reply in frame.replies:
        names = list(reply.phases)
        marks = active[..., names]
        if np.any(marks.sum(axis=-1) != 1):
            return None
        symbols = np.take_along_axis(waves[..., names], marks.argmax(axis=-1)[..., None], axis=-1)
        slots.append(symbols[..., 0])
    return np.stack(slots, axis=-1)


@cache
def perfect_books():
    squares = [sum(rows, ()) for rows in product(tuple(permutations(ALPHABET)), repeat=3)
               if all(len(set(column)) == 3 for column in zip(*rows, strict=True))]
    positions = tuple(product(ALPHABET, repeat=2))
    return tuple(frozenset((*index, a, b) for index, a, b in zip(positions, first, second, strict=True))
                 for first, second in product(squares, repeat=2) if len(set(zip(first, second, strict=True))) == 9)


def nominate_book(readouts):
    if readouts is None or readouts.shape[-1] != len(WORDS[0]):
        return None
    alphabets = tuple(tuple(map(int, np.unique(readouts[..., index]))) for index in range(readouts.shape[-1]))
    if any(len(alphabet) != len(ALPHABET) for alphabet in alphabets):
        return None
    observed_symbols = tuple(dict(zip(alphabet, ALPHABET, strict=True)) for alphabet in alphabets)
    train_words = {encode(word, observed_symbols) for batch in readouts for word in batch}
    candidates = [book for book in perfect_books() if train_words.isdisjoint(book)]
    if len(candidates) != 1:
        return None
    codebook = tuple(sorted(candidates[0]))
    return alphabets, codebook


def verified_book(model, held):
    if model is None or held is None:
        return False
    alphabets, book = model
    mappings = tuple(dict(zip(alphabet, ALPHABET, strict=True)) for alphabet in alphabets)
    try:
        observed = {encode(word, mappings) for batch in held for word in batch}
    except KeyError:
        return False
    return len(observed) >= 32 and observed.isdisjoint(book)


def fit_book(readouts):
    """Propose a radius-one decoder and falsify its forbidden outputs on fresh resets."""
    if readouts is None:
        return None
    train, held = readouts[:FIT_RESETS], readouts[FIT_RESETS:]
    model = nominate_book(train)
    return model if verified_book(model, held) else None


def encode(word, mappings):
    return tuple(mapping[int(value)] for mapping, value in zip(mappings, word, strict=True))


def decoder(model):
    alphabets, book = model
    mappings = tuple(dict(zip(alphabet, ALPHABET, strict=True)) for alphabet in alphabets)
    decoded = {}
    for word in WORDS:
        nearest = [centers for centers in book if sum(x != y for x, y in zip(centers, word, strict=True)) <= 1]
        if len(nearest) != 1:
            raise ValueError('a radius-one book must resolve each possible joint reply')
        decoded[word] = nearest[0]

    def infer(public):
        try:
            chosen = decoded[encode(public, mappings)]
        except KeyError:
            return None
        return tuple(alphabet[index] for alphabet, index in zip(alphabets, chosen, strict=True))

    return infer


def fit(world, reference, capability, seed, limit, *, aggregate=True):
    trials = evidence.Trials(world, capability, limit, world.baseline, lambda _: world.raw)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    if trials.available() < REFERENCE_RESETS + SURVEY_RESETS + FIT_RESETS + CHECK_RESETS or len(commands) < 2:
        return None, None, dict(status='insufficient_protected_budget', charge=0)
    passive = gather(trials, reference, REFERENCE_RESETS, 'passive_report_schedule')
    randomized = gather(trials, TimedProbe(reference, commands, f'{seed}:survey'), SURVEY_RESETS,
                        'randomized_report_schedule')
    frame = (identify(passive[0], randomized, commands, aggregate=aggregate)
             if passive is not None and randomized is not None else None)
    model, status = None, 'unresolved_reply_schedule'
    if frame:
        targeted = TimedProbe(reference, commands, f'{seed}:all_replies', frame)
        complete = gather(trials, targeted, FIT_RESETS + CHECK_RESETS, 'joint_reply_trajectories')
        model = fit_book(read_frame(complete[0], frame)) if complete is not None else None
        status = 'validated_reply_model' if model else 'unresolved_joint_decoder'
    if not trials.clean:
        status = 'unverified_protected_evidence'
    charged = world.spent - trials.start
    if charged != sum(record[2] for record in trials.receipts):
        raise ValueError('the reply survey must charge every protected interaction exactly once')
    return frame, model, dict(status=status, charge=charged)
