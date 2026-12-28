"""Fit and check a spatial hypothesis from metered action effects on public readings."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise
from random import Random

from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.persistent_event_feedback import readings
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


TAG = 'interventional_motion'
UNIFORM, DIRECTED = 16, 24


@dataclass(frozen=True)
class Geometry:
    unit: int
    turns: tuple
    forward: int
    offsets: tuple
    interact: int | None
    idle: int | None

    def pose(self, observation):
        return divmod(observation // self.unit, 4)

    def commands(self):
        permitted = {self.forward, *(action for action, _ in self.turns)}
        permitted.update(command for command in (self.interact, self.idle) if command is not None)
        return tuple(sorted(permitted))


@dataclass(frozen=True)
class Field:
    radix: int
    residue: int
    blocked: tuple
    traversable: tuple
    interactable: tuple

    def value(self, observation):
        return observation // self.residue % self.radix

    def disposition(self, observation, goals=()):
        value = self.value(observation)
        if value in goals:
            return 'goal'
        if value in self.traversable:
            return 'open'
        if value in self.interactable:
            return 'door'
        return 'block' if value in self.blocked else None


class Uniform:
    guards, table = {}, {}

    def __init__(self, commands, fallback, seed):
        self.representation = self
        self.commands, self.fallback = commands, fallback
        self.random = Random(seed)

    def start(self, _observation):
        return ()

    def advance(self, _state, _action, _observation):
        return ()

    def action(self, _state, _remaining, abort=False):
        return self.fallback if abort else self.random.choice(self.commands)


def transitions(episode):
    return tuple((before, command, after)
                 for (before, after), (_, command, _) in zip(pairwise(readings(episode)), episode.trace)
                 if before and after)


def possible_turns(rows, commands):
    units = defaultdict(set)
    for action in commands:
        deltas = {after-before for before, command, after in rows if command == action}
        if len(deltas) != 2:
            continue
        short = min(deltas, key=abs)
        if short and -3*short in deltas:
            units[abs(short)].add((action, 1 if short > 0 else -1))
    return tuple((unit, tuple(sorted(turns))) for unit, turns in sorted(units.items())
                 if len(turns) == 2 and {sign for _, sign in turns} == {-1, 1})


def pose(observation, unit):
    return divmod(observation // unit, 4)


def turns_hold(rows, unit, turns):
    for action, change in turns:
        observed = [(pose(before, unit), pose(after, unit)) for before, command, after in rows if command == action]
        if len(observed) < 8 or any(p != q or (heading+change) % 4 != last for (p, heading), (q, last) in observed):
            return False
    return True


def translation(rows, unit, action):
    observed = [Counter() for _ in range(4)]
    for before, command, after in rows:
        if command != action:
            continue
        p, heading = pose(before, unit)
        q, other = pose(after, unit)
        if heading != other:
            return None
        if p != q:
            observed[heading][q-p] += 1
    if any(len(group) != 1 or group.total() < 2 for group in observed):
        return None
    return tuple(next(iter(group)) for group in observed)


def fit_geometry(training, validation, commands):
    models = []
    for unit, turns in possible_turns(training, commands):
        if not turns_hold(validation, unit, turns):
            continue
        other = set(commands) - {action for action, _ in turns}
        for forward in sorted(other):
            first = translation(training, unit, forward)
            second = translation(validation, unit, forward)
            if first is None or first != second or first[0] != -first[2] or first[1] != -first[3]:
                continue
            if abs(first[0]) == abs(first[1]):
                continue
            modifiers = [command for command in sorted(other-{forward}) if all(
                any(c == command and a != b and pose(a, unit) == pose(b, unit) for a, c, b in rows)
                for rows in (training, validation))]
            idle = []
            for command in sorted(other-{forward}):
                evidence = [[a == b for a, c, b in rows if c == command] for rows in (training, validation)]
                if all(len(kept) >= 8 and all(kept) for kept in evidence):
                    idle.append(command)
            models.append(Geometry(unit, turns, forward, first, modifiers[0] if len(modifiers) == 1 else None,
                                   idle[0] if len(idle) == 1 else None))
    return models[0] if len(models) == 1 else None


def field_sizes(unit):
    for radix in range(2, 17):
        rest, places = unit, []
        while rest > 1 and rest % radix == 0:
            rest //= radix
            places.append(radix**len(places))
        if rest == 1 and len(places) >= 3:
            yield from ((radix, residue) for residue in places)


def action_effects(rows, geometry):
    effects = [[] for _ in range(4)]
    for before, command, after in rows:
        previous, heading = geometry.pose(before)
        current, other = geometry.pose(after)
        if command == geometry.forward and heading == other:
            effects[heading].append((before, after, int(previous != current)))
        elif command == geometry.interact and heading == other and previous == current and before != after:
            effects[heading].append((before, after, 2))
    return effects


def field_evidence(examples, radix, residue):
    groups = defaultdict(Counter)
    for before, after, effect in examples:
        value = before // residue % radix
        if effect == 2 and value == after // residue % radix:
            effect = 3
        groups[value][effect] += 1
    return groups


def fit_fields(training, validation, geometry):
    features = tuple(field_sizes(geometry.unit))
    result = []
    for fit, check in zip(action_effects(training, geometry), action_effects(validation, geometry), strict=True):
        candidates = []
        for radix, residue in features:
            left, right = (field_evidence(rows, radix, residue) for rows in (fit, check))
            moves = {key for key, c in left.items() if c[1] >= 3 and not c[0]}
            blocks = {key for key, c in left.items() if c[0] >= 3 and not c[1]}
            known_open = tuple(sorted(key for key in moves if right[key][1] >= 2 and not right[key][0]))
            known_blocked = tuple(sorted(key for key in blocks if right[key][0] >= 2 and not right[key][1]))
            if not known_open or not known_blocked:
                continue
            usable = tuple(sorted(key for key, count in left.items() if count[2] and right[key][2]))
            relevant = sum(left[key][0]+left[key][1] for key in moves | blocks)
            affected, unchanged = (sum(count[index] for count in left.values()) for index in (2, 3))
            alignment = affected / (affected + unchanged) if affected else 0.
            field = Field(radix, residue, known_blocked, known_open, usable)
            candidates.append(((alignment, relevant), field))
        result.append(max(candidates, key=lambda value: value[0])[1] if candidates else None)
    return tuple(result)


class FrontierPolicy:
    guards, table = {}, {}

    def __init__(self, geometry, fallback, fields=(), *, retry=False, evidence=False):
        self.representation = self
        self.geometry, self.fallback = geometry, fallback
        self.fields, self.retry, self.evidence = fields, retry, evidence
        self.turns = dict(self.geometry.turns)

    def public(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        token = self.public(observation)
        point = self.geometry.pose(token)
        self.invalid = False
        self.ended = not token
        self.visited = {point[0]}
        return point, (), 0, token

    def agrees(self, old, new, command):
        if command in self.turns:
            return new == (old[0], (old[1]+self.turns[command]) % 4)
        if command == self.geometry.forward:
            return new in (old, (old[0]+self.geometry.offsets[old[1]], old[1]))
        return new == old

    def advance(self, state, action, observation):
        original, known, stage, earlier = state
        token = self.public(observation)
        if not token:
            self.ended = True
            return state
        point = self.geometry.pose(token)
        self.invalid |= action != self.fallback and not self.agrees(original, point, action)
        if self.invalid:
            return state
        self.visited.add(point[0])
        links = dict(known)
        if action == self.geometry.forward:
            if point[0] != original[0]:
                links[original] = point[0]
            elif not stage and original not in links and self.geometry.interact is not None:
                return point, known, 1, token
            else:
                links[original] = None
        elif action == self.geometry.interact and stage in (1, 3):
            return point, known, 3 if self.retry and stage == 1 and earlier == token else 2, token
        return point, tuple(sorted(links.items())), 0, token

    def neighbors(self, point, links):
        place, heading = point
        yield from (((place, (heading+step) % 4), command) for command, step in self.geometry.turns)
        if links.get(point) is not None:
            yield (links[point], heading), self.geometry.forward

    def search(self, origin, edges, select, adjacent, remaining):
        queue = deque(((origin, None, 0),))
        visited, ranked = {origin}, []
        while queue:
            point, first, cost = queue.popleft()
            if cost >= remaining:
                break
            priority = select(point)
            if priority is not None:
                action = self.geometry.forward if first is None else first
                if priority == 0 and not self.fields:
                    return action
                ranked.append((cost+priority, len(ranked), action))
            for move, command in adjacent(point, edges):
                if move not in visited:
                    queue.append((move, command if first is None else first, cost+1))
                    visited.add(move)
        return min(ranked)[-1] if ranked else None

    def action(self, state, remaining, abort=False):
        if abort or self.invalid:
            return self.fallback
        if self.ended:
            return self.geometry.idle if self.geometry.idle is not None else self.fallback
        origin, known, stage, token = state
        if stage:
            return self.geometry.interact if stage in (1, 3) else self.geometry.forward
        edges = dict(known)

        def priority(point):
            if point in edges:
                return None
            if not self.fields:
                return 0
            field = self.fields[point[1]] if point[0] == origin[0] else None
            reading = field.disposition(token) if field else None
            destination = point[0]+self.geometry.offsets[point[1]]
            return -2*(reading == 'open') + 4*(reading == 'block') + 3*(destination in self.visited)

        chosen = self.search(origin, edges, priority, self.neighbors, remaining)
        return self.fallback if chosen is None else chosen


class MapPolicy(FrontierPolicy):
    """Project checked categorical availability into unvisited positions."""

    def __init__(self, geometry, fallback, fields, targets, *, evidence=False):
        super().__init__(geometry, fallback, fields, retry=True, evidence=evidence)
        self.targets = targets

    def start(self, observation):
        state = super().start(observation)
        self.known = {}
        self.observe(state[0][0], state[3])
        return state

    def observe(self, place, observation):
        for heading, field in enumerate(self.fields):
            if field is not None:
                reading = field.disposition(observation, self.targets[heading])
                if reading is not None:
                    self.known[place+self.geometry.offsets[heading]] = reading

    def advance(self, state, action, observation):
        result = super().advance(state, action, observation)
        token = self.public(observation)
        if token and not self.invalid:
            self.observe(result[0][0], token)
        return result

    def neighbors(self, point, links):
        yield from super().neighbors(point, links)
        place, heading = point
        target = place+self.geometry.offsets[heading]
        if place in self.visited and point not in links and self.known.get(target) in ('open', 'goal'):
            yield (target, heading), self.geometry.forward

    def action(self, state, remaining, abort=False):
        if abort or self.invalid or self.ended or state[2]:
            return super().action(state, remaining, abort)
        origin, checked, _, _ = state
        edges = dict(checked)

        def priority(point):
            target = point[0]+self.geometry.offsets[point[1]]
            if point in edges or target in self.visited:
                return None
            return {'goal': -40, 'open': -4, 'door': -2, 'block': 10}.get(self.known.get(target), 0)

        chosen = self.search(origin, edges, priority, self.neighbors, remaining)
        return super().action(state, remaining) if chosen is None else chosen


def targets_from(goals, geometry, fields):
    support = defaultdict(Counter)
    for fold, before, command in goals:
        if command == geometry.forward:
            _, heading = geometry.pose(before)
            field = fields[heading]
            if field:
                support[(heading, field.value(before))][fold] += 1
    labels = tuple(sorted({value for (_, value), counts in support.items() if min(counts[0], counts[1]) >= 1}))
    return tuple(labels if field else () for field in fields)


def encoding(geometry, fields, targets, mode):
    unit = geometry.unit, geometry.turns, geometry.forward, geometry.offsets, geometry.interact, geometry.idle
    codes = tuple(() if field is None else (field.radix, field.residue, field.blocked,
                                          field.traversable, field.interactable) for field in fields)
    return (((TAG, mode, unit, codes, targets), geometry.commands()),)


def restore(reference, rules, *, evidence=False):
    (tag, mode, model, codes, targets), commands = rules[0]
    geometry = Geometry(*model)
    fields = tuple(Field(*code) if code else None for code in codes)
    if tag != TAG or len(rules) != 1 or mode not in ('pose', 'local', 'map') or geometry.commands() != tuple(commands):
        raise ValueError('the released movement rules need a checked model and its action catalogue')
    if mode == 'map':
        policy = MapPolicy(geometry, reference.fallback, fields, targets, evidence=evidence)
    else:
        policy = FrontierPolicy(geometry, reference.fallback, fields if mode == 'local' else (),
                                retry=mode == 'local', evidence=evidence)
    return DeadlineController(policy)


def propose(world, reference, capability, deadline, seed, floor, score, *, mode):
    start = world.spent
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    cap = world.interface.horizon+1
    ordinary = capability.catalogue.ordinary
    commands = tuple(action for action in capability.allowed_commands if action != reference.fallback)
    logs, goals = [], []
    fit_start, geometry = start, None

    def finish(status, result=()):
        return result, status, dict(start=start, global_charge=fit_start-start, scope_charge=0,
                                    fit_charge=world.spent-fit_start, motion=geometry is not None,
                                    motion_resets=len(logs), motion_path_sha256=sha256(repr(logs).encode()).hexdigest())

    def record(actor, count):
        for _ in range(count):
            episode, raw, _, valid = authenticated_reset(world, checked, actor, ordinary, floor, score)
            if not valid or raw < floor:
                return 'mode_mismatch' if not valid else 'ordinary_loss'
            if raw > floor:
                for before, (_, command, outcome) in zip(readings(episode), episode.trace, strict=True):
                    if before and not outcome.observation[0]:
                        goals.append((len(logs) % 2, before, command))
                        break
            logs.append(transitions(episode))
        return 'complete'

    def fold(index):
        return tuple(step for path in logs[index::2] for step in path)

    if not commands or start+(UNIFORM+DIRECTED)*cap > deadline:
        return finish('complete')
    try:
        status = record(DeadlineController(Uniform(commands, reference.fallback, f'motion:{seed}')), UNIFORM)
        fit_start = world.spent
        if status != 'complete':
            return finish(status)
        geometry = fit_geometry(fold(0), fold(1), commands)
        if geometry is None:
            return finish('complete')
        policy = FrontierPolicy(geometry, reference.fallback, retry=True, evidence=True)
        status = record(DeadlineController(policy), DIRECTED)
        if status != 'complete':
            return finish(status)
        fields = fit_fields(fold(0), fold(1), geometry)
        if mode != 'pose' and not any(fields):
            return finish('complete')
        targets = targets_from(goals, geometry, fields)
        rules = encoding(geometry, fields, targets, mode)
        return finish('complete', ((0., TAG, rules),))
    except EnvelopeBreach:
        return finish('mode_mismatch')
