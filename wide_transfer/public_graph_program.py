"""Infer candidate weighted-graph programs from recurring public previews."""

from dataclasses import astuple, dataclass
from itertools import combinations, permutations
from math import gcd
from random import Random

from wide_transfer import evidence_selected_control as discovery


TAG = 'compiled_public_weighted_separation'
MAX_PROGRAMS, CHECKS = 64, 6


@dataclass(frozen=True)
class Frame:
    period: int
    zero: int
    cost_sets: tuple
    edge_times: tuple
    choose: int
    choices: tuple


@dataclass(frozen=True)
class Codec:
    shift: int
    inverse: int
    modulus: int
    bias: int
    vertices: int
    roles: tuple

    def number(self, word):
        return (word - self.shift) * self.inverse % self.modulus if self.modulus else word - self.shift

    def edge(self, word):
        return divmod(self.number(word) - self.bias, self.vertices)


def blocks(paths, period):
    return tuple(path[start:start + period] for path in paths for start in range(0, len(path), period))


def frame(paths):
    if len(paths) < 12 or len({len(path) for path in paths}) != 1:
        return None
    horizon = len(paths[0])
    starts = {path[0] for path in paths}
    if len(starts) != 1:
        return None
    zero = next(iter(starts))
    periods = {tuple(age for age, word in enumerate(path) if word == zero) for path in paths}
    if len(periods) != 1:
        return None
    times = next(iter(periods))
    if len(times) < 3 or horizon % times[1] or times != tuple(range(0, horizon, times[1])):
        return None
    period = times[1]
    observed = blocks(paths, period)
    support = tuple(frozenset(column) for column in zip(*observed, strict=True))
    possible = []
    for time, choices in enumerate(support):
        roles = len(choices)
        if not 4 <= roles <= 8 or time < roles + 2 or time + roles >= period:
            continue
        if any(frozenset(block[time:time + roles]) != choices for block in observed):
            continue
        if any(choices & column for age, column in enumerate(support) if not time <= age < time + roles):
            continue
        cost_sets = support[1:roles + 1]
        cost_vocab = set.union(*(set(column) for column in cost_sets))
        if not 2 <= len(cost_sets[0]) <= 8 or any(len(column) != len(cost_sets[0]) for column in cost_sets):
            continue
        if len(cost_vocab) != sum(map(len, cost_sets)) or any(cost_vocab & col for col in support[roles + 1:]):
            continue
        edges = tuple(age for age in range(roles + 1, time) if len(support[age]) > roles)
        if not roles - 1 <= len(edges) < 30 or edges != tuple(range(edges[0], edges[-1] + 1)):
            continue
        possible.append(Frame(period, zero, tuple(tuple(sorted(column)) for column in cost_sets), edges,
                              time, tuple(sorted(choices))))
    return possible[0] if len(possible) == 1 else None


def numeric_maps(fitted, observed):
    grades = len(fitted.cost_sets[0])
    alphabet = tuple(sorted({word for block in observed for word in block}))
    maximum = max(alphabet)
    proposals, seen = [], set()

    def register(modulus, stride, inverse):
        for index, support in enumerate(fitted.cost_sets):
            expected = {fitted.zero + stride * (index * grades + credit) for credit in range(1, grades + 1)}
            if modulus:
                expected = {word % modulus for word in expected}
            if set(support) != expected:
                return
        preview = (fitted.zero, inverse, modulus)
        decoded = tuple((word - fitted.zero) * inverse % modulus if modulus else word - fitted.zero for word in alphabet)
        if decoded not in seen:
            seen.add(decoded)
            proposals.append(preview)

    register(0, 1, 1)
    for modulus in range(maximum + 1, maximum + 129):
        if modulus <= 1:
            continue
        for first in fitted.cost_sets[0]:
            stride = (first - fitted.zero) % modulus
            if gcd(stride, modulus) == 1:
                register(modulus, stride, pow(stride, -1, modulus))
    return proposals


def codecs(paths, fitted):
    observed = blocks(paths, fitted.period)
    edge_words = {block[time] for block in observed for time in fitted.edge_times}
    counts = len(fitted.choices)
    outcomes, interpreted = [], set()
    for shift, inverse, modulus in numeric_maps(fitted, observed):
        numbers = Codec(shift, inverse, modulus, 0, 1, ())
        role_order = sorted(fitted.choices, key=numbers.number)
        begins = numbers.number(role_order[0])
        if [numbers.number(word) for word in role_order] != list(range(begins, begins + counts)):
            continue
        lower = min(map(numbers.number, edge_words))
        for vertices in range(counts + 2, counts + 5):
            for bias in range(max(0, lower - vertices + 1), lower + 1):
                model = Codec(shift, inverse, modulus, bias, vertices, tuple(role_order))
                decoded = tuple(model.edge(word) for word in sorted(edge_words))
                if not all(0 <= left < right < vertices for left, right in decoded):
                    continue
                if {item for edge in decoded for item in edge} != set(range(vertices)):
                    continue
                identity = decoded, model.roles
                if identity not in interpreted:
                    interpreted.add(identity)
                    outcomes.append(model)
    return outcomes[:MAX_PROGRAMS]


def confirms(paths, fitted, encoding):
    for block in blocks(paths, fitted.period):
        decoded = [encoding.edge(block[time]) for time in fitted.edge_times]
        if len(set(decoded)) != len(decoded) or any(not 0 <= left < right < encoding.vertices for left, right in decoded):
            return False
    return True


def best_cut(costs, edges, source, target):
    candidates = [(sum(price for index, price in enumerate(costs, 1) if mask & (1 << index)), mask)
                  for mask in range(0, 1 << (len(costs) + 1), 2)]
    for _, mask in sorted(candidates):
        visited = {source}
        while target not in visited:
            next_nodes = visited | {second for left, right in edges for first, second in ((left, right), (right, left))
                                    if first in visited and not mask & (1 << second)}
            if next_nodes == visited:
                return mask
            visited = next_nodes
    return None


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, definition, evidence):
        calendar, encoder, self.source, self.target, actions = definition
        self.calendar, self.codec = Frame(*calendar), Codec(*encoder)
        self.keep, self.remove = actions
        self.offers = dict(enumerate(actions))
        self.reference, self.fallback, self.representation = reference, reference.fallback, self
        self.evidence = evidence
        self.roles = {word: index for index, word in enumerate(self.codec.roles, 1)}

    def read(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        word = self.read(observation)
        return 0, self.reference.representation.start(word), (), (), None, word == self.calendar.zero, word

    def advance(self, state, command, observation):
        time, baseline, costs, edges, plan, valid, _ = state
        word = self.read(observation)
        tick = (time + 1) % self.calendar.period
        if tick == 0:
            costs, edges, plan, valid = (), (), None, word == self.calendar.zero
        elif 1 <= tick <= len(self.roles):
            cost = 1 + (self.codec.number(word) - 1) % len(self.calendar.cost_sets[tick - 1])
            costs = (*costs, cost)
            valid &= word in self.calendar.cost_sets[tick - 1]
        elif tick in self.calendar.edge_times:
            left, right = self.codec.edge(word)
            valid &= 0 <= left < right < self.codec.vertices and (left, right) not in edges
            edges = (*edges, (left, right))
        elif tick == self.calendar.choose and valid:
            plan = best_cut(costs, edges, self.source, self.target)
        return time + 1, self.reference.representation.advance(baseline, command, word), costs, edges, plan, valid, word

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        time, baseline, _, _, plan, valid, word = context
        tick = time % self.calendar.period
        if valid and plan is not None and self.calendar.choose <= tick < self.calendar.choose + len(self.roles):
            role = self.roles.get(word)
            if role is not None:
                return self.remove if plan & (1 << role) else self.keep
        return self.reference.action(baseline, remaining)


def bank(fitted, encoding, commands, seed):
    programs = []
    for codec in encoding:
        terminals = (0, *range(len(codec.roles) + 1, codec.vertices))
        for source, target in combinations(terminals, 2):
            for actions in permutations(commands, 2):
                model = astuple(fitted), astuple(codec), source, target, actions
                programs.append((((TAG, 'weighted_separation', model), ()),))
    Random(f'{seed}:graph-program-order').shuffle(programs)
    return programs[:MAX_PROGRAMS]


def candidates(paths, commands, seed):
    frames = [frame(paths[offset::2]) for offset in (0, 1)]
    fitted = frames[0] if frames[0] == frames[1] else None
    if fitted is None:
        return [], dict(frame=False, codecs=0, proposed=0)
    encodings = [codec for codec in codecs(paths[::2], fitted) if confirms(paths[1::2], fitted, codec)]
    options = bank(fitted, encodings, commands, seed)
    return options, dict(frame=True, codecs=len(encodings), proposed=len(options))


def valid_preview(words, controller):
    fitted, encoding = controller.calendar, controller.codec
    if len(words) % fitted.period:
        return False
    for block in blocks((words,), fitted.period):
        if block[0] != fitted.zero:
            return False
        if any(word not in choices for word, choices in zip(block[1:1 + len(fitted.cost_sets)], fitted.cost_sets, strict=True)):
            return False
        cut = block[fitted.choose:fitted.choose + len(fitted.choices)]
        if set(cut) != set(fitted.choices):
            return False
        if not confirms((block,), fitted, encoding):
            return False
    return True


def restore(reference, _horizon, rules, *, evidence=False):
    return discovery.base.DeadlineController(Controller(reference, rules[0][0][2], evidence))


def choose(trials, reference, programs):
    checked = 0
    threshold = trials.floor + .80 * (1. - trials.floor)
    for rules in programs:
        if trials.available() < CHECKS or not trials.clean:
            break
        checked += 1
        policy = restore(reference, trials.span - 1, rules, evidence=True)
        for _ in range(CHECKS):
            outcome = trials.sample(policy, 'weighted_graph_prediction')
            if outcome is None or outcome[1] < threshold:
                break
        else:
            return rules, checked
    return (), checked
