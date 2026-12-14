"""Build executable decisions from an identified chain of public roles."""

from heapq import nsmallest
from itertools import islice, product
from random import Random
from statistics import mean

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_frame_partition as frames
from wide_transfer import public_role_graph as graph


TAG = 'compiled_role_chain'
SOURCE, RESPONSE, CONFIRMATIONS = 24, 128, 4
MAX_BANK = 64


def build_bank(model, slots, evidence, supported, order, drives, commands, seed):
    rng = Random(seed)
    defaults = [int(sum(effect) < 0) if sum(effect) else rng.getrandbits(1) for effect in evidence]
    uncertain = [index for index, word in enumerate(supported) if word is None]

    def orientations():
        for flips in product((0, 1), repeat=len(uncertain)):
            candidate = defaults[:]
            for index, flip in zip(uncertain, flips, strict=True):
                candidate[index] ^= flip
            cost = sum(abs(sum(evidence[index])) for index, flip in zip(uncertain, flips, strict=True) if flip)
            if not cost:
                cost = sum(flips) * 1e-9
            signs = tuple(agreed if agreed is not None else tokens[bit]
                          for agreed, (_, tokens), bit in zip(supported, slots[1:], candidate, strict=True))
            yield cost, signs

    body = tuple((word, position) for position, index in enumerate(order) for word in model[3][index])
    variants = list(product(range(2), range(2), [command for command in commands if command not in drives]))
    rng.shuffle(variants)

    def candidates():
        for _, links in nsmallest(MAX_BANK, orientations()):
            for anchor, reverse, finish in variants:
                assignments = [slots[0][1][anchor]]
                for signed, (_, tokens) in zip(links, slots[1:], strict=True):
                    assignments.append(next(word for word in tokens if word != signed) if reverse else signed)
                specification = model[0], model[1], slots, tuple(assignments), body, drives, finish
                yield (((TAG, 'learned_roles', specification), ()),)

    return list(islice(candidates(), MAX_BANK))


def nominate(source, responses, commands, idle, seed, *, model=None):
    model = model or frames.fit(tuple(path for path, _ in source))
    if not model:
        return [], dict(graph=False)
    slots = graph.early_pairs(source, model[0], model[-1])
    role_source = responses[:RESPONSE // 2]
    links, drives = graph.learn_links(model, role_source, commands)
    order = graph.ordered_path(links)
    if not order or not slots:
        return [], dict(graph=False)
    first, second = (graph.responses(role_source[fold::2], model) for fold in (0, 1))
    charts = graph.observation_charts(model[-1], links, first, second, drives)
    cohorts = [graph.conditional_responses(responses[RESPONSE // 2 + fold::2], model, order, charts, slots, drives, idle)
               for fold in (0, 1)]
    if not all(cohorts):
        return [], dict(graph=True, supported=0)
    evidence, supported = graph.edge_evidence(cohorts, slots, drives)
    bank = build_bank(model, slots, evidence, supported, order, drives, commands, seed)
    return bank, dict(graph=True, supported=sum(word is not None for word in supported), bank=len(bank))


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        start, stop, slots, assignments, body, drives, finish = specification
        self.reference, self.fallback, self.representation = reference, reference.fallback, self
        self.start_clock, self.stop_clock = start, stop
        self.prefix = dict(zip((time for time, _ in slots), assignments, strict=True))
        self.body = dict(body)
        self.drives, self.finish, self.evidence = drives, finish, evidence
        self.offers = dict(enumerate((*drives, finish)))

    def read(self, observation):
        return observation[0] if self.evidence else observation

    def remember(self, time, prior, signs, reading):
        if time in self.prefix:
            signs = (*signs, 1 if reading == self.prefix[time] else -1)
        return time, prior, signs, reading

    def start(self, observation):
        reading = self.read(observation)
        return self.remember(0, self.reference.representation.start(reading), (), reading)

    def advance(self, state, command, observation):
        time, prior, signs, _ = state
        reading = self.read(observation)
        prior = self.reference.representation.advance(prior, command, reading)
        return self.remember(time + 1, prior, signs, reading)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        time, prior, signs, reading = context
        position = self.body.get(reading)
        if self.start_clock <= time < self.stop_clock and position is not None and len(signs) > position:
            desired = 1
            for sign in signs[:position + 1]:
                desired *= sign
            return self.drives[desired < 0]
        if time == self.stop_clock:
            return self.finish
        return self.reference.action(prior, remaining)


def restore(reference, _horizon, rules, *, evidence=False):
    specification = rules[0][0][2]
    return discovery.base.DeadlineController(Controller(reference, specification, evidence))


def select(trials, reference, bank):
    tested, promising = 0, 0
    for rules in bank:
        if trials.available() < CONFIRMATIONS + 1:
            break
        tested += 1
        actor = restore(reference, trials.span - 1, rules, evidence=True)
        observed = trials.sample(actor, 'compiled_graph_query')
        if observed is None:
            break
        if observed[1] <= trials.floor:
            continue
        promising += 1
        checks = trials.gather(actor, CONFIRMATIONS, 'compiled_graph_holdout')
        if len(checks) != CONFIRMATIONS:
            break
        if mean(raw for _, raw in checks) - trials.floor > .50 * (1. - trials.floor):
            return rules, tested, promising
    return (), tested, promising
