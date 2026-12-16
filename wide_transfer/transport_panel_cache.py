"""Schedule admissions in a cache under a hidden, correlated workload."""

from itertools import combinations
from random import Random

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


CAPACITY, PAGES, REQUESTS = 3, 8, 48
HORIZON = REQUESTS + 1
SETS = tuple(sum(1 << page for page in part) for size in range(CAPACITY + 1)
             for part in combinations(range(PAGES), size))
SET_INDEX = {mask: index for index, mask in enumerate(SETS)}


def alternatives(mask, page):
    bit = 1 << page
    if bit & mask:
        choices = [mask]
    elif mask.bit_count() < CAPACITY:
        choices = [mask, mask | bit]
    else:
        choices = [mask, *((mask ^ (1 << old)) | bit for old in range(PAGES) if mask & (1 << old))]
    return [SET_INDEX[choice] for choice in choices + [mask] * (CAPACITY + 1 - len(choices))]


FOLLOWING = np.array([[alternatives(mask, page) for mask in SETS] for page in range(PAGES)])
MISSES = np.array([[not mask & (1 << page) for mask in SETS] for page in range(PAGES)], dtype=float)


def payout(cost, floor):
    return floor + (1. - floor) * min(1., max(0., (.86 - cost / REQUESTS) / .56))


def best_cost(trace):
    """Clairvoyant minimum over every legal cache set for this request trace."""
    value = np.zeros(len(SETS))
    for page, cost in reversed(trace):
        value = cost * MISSES[page] + value[FOLLOWING[page]].min(axis=1)
    return float(value[SET_INDEX[0]])


def workload(rng, mode, law):
    if rng.random() < (.17 if law == "dynamics" else .07):
        mode = 1 - mode
    hot = (0, 2, 4, 7) if mode == 0 else (1, 3, 5, 6)
    if rng.random() < (.79 if law == "dynamics" else .92):
        page = rng.choices(hot, weights=(5, 3, 2, 1), k=1)[0]
    else:
        page = rng.randrange(PAGES)
    cost = (1.45 if page in (1, 2, 4, 6) else .55) if law == "objective" else 1.
    return mode, page, cost * rng.uniform(.88, 1.12)


def visible_page(page, law):
    if page is None:
        return None
    return page % 4 if law == "observation" else page


def visible_one_hot(page):
    return tuple(int(page == candidate) for candidate in range(PAGES))


class Cache:
    actions = tuple(range(CAPACITY + 1))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens((0,) * 34, (1,) * 34)

    def observe(self, law):
        self.public_request = visible_page(self.page, law)
        self.public_slots = tuple(visible_page(page, law) for page in self.slots)
        self.public_hit = self.page in self.slots
        features = (*visible_one_hot(self.public_request),
                    *(bit for page in self.public_slots for bit in visible_one_hot(page)),
                    int(self.public_hit), self.spent / REQUESTS)
        return self.encoder.read(features, revision=law == "observation")

    def request(self, law):
        self.mode, self.page, self.latency = workload(self.stream, self.mode, law)
        self.trace.append((self.page, self.latency))

    def reset(self, regime, active):
        self.stream = Random(self.rng.getrandbits(64))
        self.mode = self.stream.randrange(2)
        self.slots = [None] * CAPACITY
        self.trace, self.spent, self.cost = [], 0, 0.
        self.encoder.reset()
        law = regime if active else "stationary"
        self.request(law)
        return self.observe(law)

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        if law == "actions":
            command = (command + 1) % len(self.actions)
        if self.page not in self.slots:
            self.cost += self.latency
            if command:
                self.slots[command - 1] = self.page
        self.spent += 1
        if self.spent == REQUESTS:
            floor = 0. if regime in OUTSIDE else self.floor
            return self.observe(law), payout(self.cost, floor), True
        self.request(law)
        return self.observe(law), 0., False

    def close(self):
        pass


class CacheWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law
        self.frequency = np.zeros(PAGES)
        self.recent = np.full(PAGES, -REQUESTS)
        self.clock = 0

    def action(self):
        request, slots = self.task.public_request, self.task.public_slots
        self.frequency *= .88
        self.frequency[request] += 1.
        self.recent[request] = self.clock
        self.clock += 1

        def priority(page):
            if page is None:
                return -1., -REQUESTS
            weight = ((1.45 if page in (1, 2, 4, 6) else .55) if self.law == "objective" else 1.)
            return weight * self.frequency[page] + .03 * self.recent[page], self.recent[page]

        weakest = min(range(CAPACITY), key=lambda slot: priority(slots[slot]))
        command = 0 if self.task.public_hit or priority(request) < priority(slots[weakest]) else weakest + 1
        return (command - 1) % len(self.task.actions) if self.law == "actions" else command


def clairvoyant_returns(seed, law, floor, count):
    rng = Random(seed)
    rows = []
    for _ in range(count):
        stream = Random(rng.getrandbits(64))
        mode, trace = stream.randrange(2), []
        for _ in range(REQUESTS):
            mode, page, cost = workload(stream, mode, law)
            trace.append((page, cost))
        rows.append(payout(best_cost(trace), floor))
    return rows
