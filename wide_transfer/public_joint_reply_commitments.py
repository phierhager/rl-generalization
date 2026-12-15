"""Use protected terminal outcomes to resolve decision rules over joint replies."""

from itertools import combinations, permutations, product
from math import comb
from random import Random

import numpy as np

from wide_transfer import public_joint_reply_development as replies


def action_tables(book, width, commands):
    """Enumerate a shared response alphabet and arbitrary request-to-field alignment."""
    book = np.asarray(book)
    assignments = np.asarray(tuple(permutations(range(width))))
    decoded = book.T[assignments]
    tables = []
    for palette in combinations(range(commands), 3):
        labels = np.asarray(tuple(permutations(palette)))
        relabel = labels[np.asarray(tuple(product(range(len(labels)), repeat=width)))]
        aligned = np.broadcast_to(relabel[:, None, :, None, :],
                                  (len(relabel), len(decoded), width, len(book), len(palette)))
        keys = np.broadcast_to(decoded[None, ..., None], (*aligned.shape[:-1], 1))
        tables.append(np.take_along_axis(aligned, keys, axis=-1)[..., 0].reshape(-1, width, len(book)))
    return np.concatenate(tables).astype(np.int8)


def future_weight(cycles, actions):
    """Probability of observing a positive terminal label under uniform future commands."""
    p = 1 / actions
    weight = np.zeros((cycles, cycles + 1, cycles + 1, cycles + 1))
    for later in range(cycles):
        probabilities = [comb(later, successes) * p**successes * (1-p)**(later-successes)
                         for successes in range(later + 1)]
        for correct in range(cycles + 1):
            for threshold in range(1, cycles + 1):
                influence = sum(probabilities[max(0, threshold - correct):])
                weight[later, correct, 1:threshold + 1, threshold:] += influence
    return weight


class Rules:
    def __init__(self, book, requests, commands, cycles, seed, hypotheses=None):
        self.commands, self.cycles = commands, cycles
        self.random = Random(seed)
        self.future = future_weight(cycles, len(commands))
        self.tables = action_tables(book, len(requests), len(commands)) if hypotheses is None else hypotheses
        self.lower = np.ones(len(self.tables), dtype=np.int8)
        self.upper = np.full(len(self.tables), cycles, dtype=np.int8)

    def begin(self, adaptive):
        self.counts = np.zeros(len(self.tables), dtype=np.int8)
        self.selected = None if adaptive else self.tables[self.random.randrange(len(self.tables))]

    def choose(self, request, word, visited, omit=None):
        predictions = self.tables[:, request, word]
        if self.selected is None:
            left = max(0, self.cycles - visited - 1)
            score = self.future[left, self.counts, self.lower, self.upper]
            more = self.future[left, self.counts + 1, self.lower, self.upper]
            contrast = np.bincount(predictions, weights=more-score, minlength=len(self.commands))
            positive = (score.sum() + contrast) / (self.upper - self.lower + 1).sum()
            diversity = np.minimum(positive, 1. - positive)
            if omit is not None:
                diversity[omit] = -np.inf
            best = np.flatnonzero(np.isclose(diversity, diversity.max(), rtol=1.e-9, atol=1.e-12))
            action = self.random.choice(best)
        else:
            action = self.selected[request, word]
        self.counts += predictions == action
        return int(action)

    def observe(self, positive):
        if positive:
            self.upper = np.minimum(self.upper, self.counts)
        else:
            self.lower = np.maximum(self.lower, self.counts + 1)
        keep = self.lower <= self.upper
        self.tables, self.lower, self.upper = self.tables[keep], self.lower[keep], self.upper[keep]

    def reuse(self, visits, positive):
        self.begin(True)
        for request, word, action in visits:
            self.counts += self.tables[:, request, word] == action
        self.observe(positive)

    def best(self):
        weights = (self.upper - self.lower + 1).astype(np.int64)
        votes = np.stack([np.tensordot(weights, self.tables == command, axes=(0, 0))
                          for command in range(len(self.commands))])
        return votes.argmax(axis=0)


class Claims(replies.TimedProbe):
    def __init__(self, reference, commands, frame, model, choose, *, evidence=True):
        super().__init__(reference, commands, None, frame, evidence=evidence)
        alphabets, book = model
        read = replies.decoder(model)
        public_book = [tuple(alphabet[index] for alphabet, index in zip(alphabets, word, strict=True))
                       for word in book]
        ranks = {word: index for index, word in enumerate(public_book)}
        self.request = {label: index for index, label in enumerate(frame.observed[frame.request])}
        self.slot = {phase: slot for slot, reply in enumerate(frame.replies) for phase in reply.phases}
        self.lookup = lambda values: ranks.get(read(values))
        self.choose = choose
        self.prefer_displacement = False

    def start(self, observation):
        self.visited = 0
        self.choices = []
        return super().start(observation), (None,) * len(self.frame.replies), self.reading(observation)

    def advance(self, state, action, observation):
        underlying, memory, _ = state
        advanced = super().advance(underlying, action, observation)
        phase = advanced[0] % self.frame.period
        current = self.reading(observation)
        if phase == 0:
            memory = (None,) * len(self.frame.replies)
        elif phase in self.slot and current not in self.frame.observed[phase]:
            column = self.slot[phase]
            memory = (*memory[:column], current, *memory[column+1:])
        return advanced, memory, current

    def action(self, state, remaining, abort=False):
        underlying, memory, current = state
        if not abort and underlying[0] % self.frame.period == self.frame.request and current in self.request:
            word = self.lookup(memory) if None not in memory else None
            if word is not None:
                request = self.request[current]
                baseline = self.reference.action(underlying[1], remaining) if self.prefer_displacement else None
                if baseline in self.commands:
                    action = self.choose(request, word, self.visited, omit=self.commands.index(baseline))
                else:
                    action = self.choose(request, word, self.visited)
                self.visited += 1
                self.choices.append((request, word, action))
                return self.commands[action]
        return super().action(underlying, remaining, abort)


def fit(world, reference, capability, frame, model, cutoff, seed, *,
        adaptive, stop_when_identified=True, prefer_displacement=False, hypotheses=None, max_queries=None,
        inherited=(), records=None):
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    requests = frame.observed[frame.request]
    if not 3 <= len(commands) <= 4 or len(requests) != len(frame.replies) or len(requests) != 4:
        return None, dict(status='unresolved_commitment_roles', interactions=0)
    trials = replies.evidence.Trials(world, capability, cutoff, world.baseline, lambda _: world.raw)
    cycles = world.interface.horizon // frame.period
    active = Rules(model[1], requests, commands, cycles, seed, hypotheses)
    for visits, positive in inherited:
        active.reuse(visits, positive)
    actor = Claims(reference, commands, frame, model, active.choose)
    assignment = Random(f'{seed}:displacement-probes')
    positives, visited, first_positive, unresolved = sum(outcome for _, outcome in inherited), 0, None, 0
    while len(active.tables) and trials.available() and (max_queries is None or visited + unresolved < max_queries):
        active.begin(adaptive)
        actor.prefer_displacement = adaptive and prefer_displacement and not positives and assignment.random() < .75
        observed = trials.sample(replies.DeadlineController(actor), 'terminal_alignment_query')
        if observed is None:
            break
        if actor.visited != cycles:
            unresolved += 1
            continue
        visited += 1
        positive = observed[1] > trials.floor
        if records is not None:
            records.append((tuple(actor.choices), positive))
        if positive:
            if first_positive is None:
                first_positive = visited
            positives += 1
        active.observe(positive)
        if stop_when_identified and positives and len(active.tables) == 1:
            break
    proposal = active.best() if len(active.tables) and positives and trials.clean else None
    status = 'ready' if proposal is not None else 'unresolved_goal'
    if not len(active.tables):
        status = 'falsified_goal_model'
    if not trials.clean:
        status = 'unverified_protected_evidence'
    charged = world.spent - trials.start
    if sum(receipt[2] for receipt in trials.receipts) != charged:
        raise ValueError('terminal objective queries must charge every protected interaction')
    return proposal, dict(status=status, interactions=charged, queries=visited,
                          positive_queries=positives, first_positive=first_positive,
                          incomplete_contexts=unresolved, remaining_rules=len(active.tables))
