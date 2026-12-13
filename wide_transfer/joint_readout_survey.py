"""Discover active reading opportunities with reset-level randomized assignments."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
from random import Random

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.persistent_event_feedback import readings


MIN_CELL, MIN_LIFT = 2, .25


@dataclass(frozen=True)
class Trial:
    assignment: dict
    history: tuple
    edits: tuple = ()


@dataclass(frozen=True)
class Offer:
    commands: tuple
    token: int
    age: int
    lift: float


class CueCommands:
    """Apply a public cue program after the prespecified pretreatment snapshot."""

    guards, table = {}, {}

    def __init__(self, reference, commands, start_age, *, by_marker=None):
        self.reference, self.fallback = reference, reference.fallback
        self.representation = self
        self.commands = commands
        self.start_age = start_age
        self.by_marker = by_marker

    def start(self, observation):
        token = observation[0]
        return self.reference.representation.start(token), 0, token, None

    def advance(self, state, action, observation):
        original, age, _, marker = state
        token = observation[0]
        age += 1
        if age == self.start_age:
            marker = token
        return self.reference.representation.advance(original, action, token), age, token, marker

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        original, age, token, marker = state
        commands = self.commands if self.by_marker is None else self.by_marker.get(marker, self.by_marker.get(None, {}))
        if age > self.start_age and token in commands:
            return commands[token]
        return self.reference.action(original, remaining)


def record(episode, reference, assignment, marker_at):
    history = readings(episode)
    prior = reference.representation.start(history[0])
    edits = []
    for age, (remaining, action, outcome) in enumerate(episode.trace):
        cue = history[age]
        if age > marker_at and assignment.get(cue) == action and action != reference.action(prior, remaining):
            edits.append((age, cue, action))
        prior = reference.representation.advance(prior, action, outcome.observation[0])
    return Trial(assignment, history, tuple(edits))


def pretreatment_marker(paths, cutoff=8):
    """Require a reproducible early categorical split before any tested command."""
    for age in range(1, min(cutoff, *(len(path) for path in paths))):
        whole = [path[age] for path in paths]
        kinds = sorted(set(whole))
        if not 2 <= len(kinds) <= 4 or any(path.count(path[age]) != 1 for path in paths):
            continue
        if all(Counter(whole[fold::2])[kind] >= MIN_CELL for fold, kind in product(range(2), kinds)):
            return age, tuple(kinds)
    return -1, ()


def compare_masks(assignment, outcomes):
    full = assignment[0]
    for mask in assignment[1:]:
        full &= mask
    if len(assignment) == 2:
        left, right = assignment
        groups = full, left & ~right, right & ~left, ~(left | right)
    else:
        groups = full, ~full
    sizes = tuple(mask.bit_count() for mask in (group & outcomes[0] for group in groups))
    if min(sizes) < MIN_CELL:
        return None
    rates = [((mask & outcomes[1]).bit_count() / size) for mask, size in zip(groups, sizes, strict=True)]
    return rates[0] - max(rates[1:])


def screen(rows, cues, menu, passive, context, size, after):
    """Rank preassigned full versus omission contrasts in separate reset folds."""
    age, marker = context
    folds = [tuple(row for row in rows[split::2] if marker is None or row.history[age] == marker)
             for split in range(2)]
    if any(not fold for fold in folds):
        return ()
    tokens = tuple(sorted(set.intersection(*(set().union(*(set(r.history) for r in fold)) for fold in folds)) - passive))
    commands = tuple(product(cues, menu))
    eligible = []
    for items in combinations(commands, size):
        if len({cue for cue, _ in items}) != size:
            continue
        masks = [tuple(sum(1 << i for i, row in enumerate(fold) if row.assignment.get(cue) == action)
                       for cue, action in items) for fold in folds]
        for token in tokens:
            hits, times = [], []
            for fold, assignment in zip(folds, masks, strict=True):
                reached = []
                for i, row in enumerate(fold):
                    try:
                        index = row.history.index(token, max(age, after)+1)
                    except ValueError:
                        continue
                    reached.append(i)
                    if all(mask & (1 << i) for mask in assignment):
                        if all(cue in row.history[age+1:index] for cue, _ in items):
                            times.append(index)
                hits.append(compare_masks(assignment, ((1 << len(fold))-1, sum(1 << i for i in reached))))
            if None not in hits and min(hits) >= MIN_LIFT and times:
                eligible.append(Offer(items, token, sorted(times)[len(times)//2], min(hits)))
    return tuple(sorted(eligible, key=lambda item: (item.age, -item.lift, item.commands, item.token)))


def witnessed_bundles(rows, passive, context, after):
    """Propose observed three-command prefixes for a fresh targeted omission test."""
    age, marker = context
    exposed = {}
    for row in rows:
        if marker is not None and row.history[age] != marker:
            continue
        if len({cue for _, cue, _ in row.edits}) < 3:
            continue
        for time, token in enumerate(row.history):
            if time <= after or token in passive:
                continue
            prefix = tuple(sorted({(cue, action) for when, cue, action in row.edits if when < time}))
            if len(prefix) == 3:
                exposed.setdefault((prefix, token), []).append(time)
    return tuple(Offer(commands, token, sorted(times)[len(times)//2], 0.)
                 for (commands, token), times in sorted(exposed.items()))


def related_symbols(rows, offer, passive, context):
    """Combine variants at similar arrival times under the selected assignment."""
    age, marker = context
    visits = Counter()
    for row in rows:
        if marker is not None and row.history[age] != marker:
            continue
        if all(row.assignment.get(cue) == action for cue, action in offer.commands):
            left = max(offer.age-6, age+1)
            visits.update(set(row.history[left:offer.age+7])-passive)
    return tuple(sorted({offer.token, *(token for token, n in visits.items() if n >= MIN_CELL)}))


def assignments(cues, menu, count, width, seed):
    rng = Random(f'protected-readout-assignments:{seed}')
    order = list(range(len(cues)))
    for index in range(count):
        if width == 1:
            if index % len(cues) == 0:
                rng.shuffle(order)
            target = (cues[order[index % len(cues)]],)
        else:
            target = cues
        yield {cue: rng.choice(menu) for cue in target}


def validation(sample, reference, preset, offer, symbols, context, repeats, seed):
    """Reproduce a selected effect with fresh complete and proper omission arms."""
    age, marker = context
    programs = tuple(dict(subset) for width in reversed(range(len(offer.commands)+1))
                     for subset in combinations(offer.commands, width))
    roster = list(range(len(programs)))*repeats
    Random(f'protected-readout-validation:{seed}').shuffle(roster)
    coverage, exposed, observed = Counter(), Counter(), set()
    symbols = frozenset(symbols)
    for arm in roster:
        actor = CueCommands(reference, preset | programs[arm], age)
        episode, _, safe = sample(DeadlineController(actor))
        if not safe:
            return (), frozenset(), True
        history = readings(episode)
        if marker is None or history[age] == marker:
            coverage[arm] += 1
            scope = history[age+1:]
            exposed[arm] += not symbols.isdisjoint(scope)
            if arm == 0:
                observed.update(scope)
    counts = tuple((coverage[arm], exposed[arm]) for arm in range(len(programs)))
    return counts, frozenset(observed), False


def accepted(counts):
    if not counts or min(n for n, _ in counts) < MIN_CELL:
        return False
    full, *others = (wins/n for n, wins in counts)
    return full - max(others) >= .5
