"""Compose direct and passive decisions on an identified rooted role graph."""

from itertools import product
from random import Random

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_ordered_composition as composition
from wide_transfer.public_tree_effects import depths


TAG = 'compiled_rooted_roles'
PAYOFF_REPEATS, PAYOFF_FRACTION = 10, .80


def selectors(links, root, root_slot, anchor, slots, cues, flip):
    orders = depths(links)
    paths = {root: ((slots[root_slot][0], slots[root_slot][1], anchor),)}
    for index in sorted(range(len(links)), key=orders.__getitem__):
        if index == root:
            continue
        slot, selected, _, _ = cues[index]
        clock, words = slots[slot]
        sign = next(word for word in words if word != selected) if flip else selected
        paths[index] = (*paths[links[index]], (clock, words, sign))
    return paths


def bank(model, links, slots, drives, cues, commands, seed, routes, *, chosen_root=None, require_cues=False):
    if not model or not depths(links) or not slots or len(drives) != 2:
        return []
    root = links.index(None) if chosen_root is None else chosen_root
    root_slots = sorted(set(range(len(slots))) - {item[0] for item in cues.values()})
    finishes = [command for command in commands if command not in drives]
    roles = tuple((word, index) for index, group in enumerate(model[-1]) for word in group)
    rng = Random(seed)
    options = []
    for route in routes:
        if route == 'all_roles' and (len(cues) != len(links) - 1 or len(root_slots) != 1):
            continue
        variants = list(product(root_slots, (0, 1), finishes, (False, True) if route == 'all_roles' else (False,)))
        rng.shuffle(variants)
        for slot, direction, finish, flip in variants:
            clock, words = slots[slot]
            paths = {root: ((clock, words, words[direction]),)} if route == 'root_only' else selectors(
                links, root, slot, words[direction], slots, cues, flip)
            specification = model[0], model[1], roles, tuple(paths.items()), drives, finish
            if require_cues:
                specification = (*specification, True)
            options.append((((TAG, route, specification), ()),))
    return options[:composition.MAX_BANK]


class Controller:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        self.first, self.last, body, program, self.drives, self.finish, *settings = specification
        self.reference, self.fallback, self.representation = reference, reference.fallback, self
        self.role, self.program, self.evidence = dict(body), dict(program), evidence
        self.watch = {time: frozenset(words) for _, clauses in program for time, words, _ in clauses}
        self.require_cues = bool(settings and settings[0])
        self.offers = dict(enumerate((*self.drives, self.finish)))

    def read(self, observation):
        return observation[0] if self.evidence else observation

    def keep(self, clock, prior, retained, reading):
        if clock in self.watch:
            retained = (*retained, (clock, reading))
        return clock, prior, retained, reading

    def start(self, observation):
        reading = self.read(observation)
        return self.keep(0, self.reference.representation.start(reading), (), reading)

    def advance(self, state, command, observation):
        clock, prior, retained, _ = state
        reading = self.read(observation)
        prior = self.reference.representation.advance(prior, command, reading)
        return self.keep(clock + 1, prior, retained, reading)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        clock, prior, retained, reading = context
        known = dict(retained)
        if self.require_cues and clock >= self.first and any(known.get(time) not in words for time, words in self.watch.items()):
            return self.reference.action(prior, remaining)
        if self.first <= clock < self.last:
            clauses = self.program.get(self.role.get(reading))
            if clauses and all(known.get(time) in words for time, words, _ in clauses):
                return self.drives[sum(known[time] != sign for time, _, sign in clauses) % 2]
        if clock == self.last:
            return self.finish
        return self.reference.action(prior, remaining)


def restore(reference, _horizon, rules, *, evidence=False):
    return discovery.base.DeadlineController(Controller(reference, rules[0][0][2], evidence))


def archive_compatible(paths, rules):
    start, stop, body, program, _, _ = rules[0][0][2][:6]
    role = dict(body)
    expected = set(role.values())
    period = len(expected)
    if not paths or not period or (stop - start) % period or any(len(path) <= stop for path in paths):
        return False
    cue_slots = {time: set(words) for _, clauses in program for time, words, _ in clauses}
    for time, words in cue_slots.items():
        if any({path[time] for path in paths[fold::2]} != words for fold in (0, 1)):
            return False
    return all({role.get(word) for word in path[time:time + period]} == expected
               for path in paths for time in range(start, stop, period))


def rebind_bank(rules, commands):
    _, route, model = rules[0][0]
    start, stop, body, program, drives, finish, *settings = model
    if not set(drives) <= set(commands):
        return []
    candidates = [action for action in dict.fromkeys((finish, *commands)) if action in commands and action not in drives]
    bank = []
    for terminal, flip_root, flip_edges in product(candidates, (False, True), (False, True) if route == 'all_roles' else (False,)):
        patched = []
        for role, clauses in program:
            signatures = []
            for index, (time, words, sign) in enumerate(clauses):
                flip = flip_root if index == 0 else flip_edges
                token = next(word for word in words if word != sign) if flip else sign
                signatures.append((time, words, token))
            patched.append((role, tuple(signatures)))
        bank.append((((TAG, route, (start, stop, body, tuple(patched), drives, terminal, *settings)), ()),))
    return bank


def select_high_payoff(trials, reference, options):
    threshold = trials.floor + PAYOFF_FRACTION * (1 - trials.floor)
    tested = first_positive = 0
    for rules in options:
        if trials.available() < PAYOFF_REPEATS:
            break
        controller = restore(reference, trials.span - 1, rules, evidence=True)
        tested += 1
        for repeat in range(PAYOFF_REPEATS):
            outcome = trials.sample(controller, 'rooted_high_payoff')
            if outcome is None or outcome[1] < threshold:
                break
            first_positive += repeat == 0
        else:
            return rules, tested, first_positive
        if not trials.clean:
            break
    return (), tested, first_positive
