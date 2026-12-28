"""Infer controllable terminal states before seeing positive terminal credit."""

from collections import Counter, defaultdict, deque
from statistics import mean


SCOUTS, SEARCH_LIMIT = 48, 35
MIN_MOVE_SUPPORT = 6
MIN_CUE_STABILITY, MIN_MODEL_MATCH = .98, .95
MIN_STATE_COUNT, MAX_STATE_COUNT = 8, 72


def projected_width(training, held, idle):
    partitions = [[row for row in cohort if row[2] == idle and row[1] != row[3]] for cohort in (training, held)]
    fit, check = partitions
    if min(map(len, partitions)) < 24:
        return None

    def stable(rows, width):
        return mean(old//width == new//width for _, old, _, new in rows)

    width = next((value for value in range(2, 129) if len({row[1]//value for row in fit}) >= MIN_STATE_COUNT
                  and stable(fit, value) >= MIN_CUE_STABILITY), None)
    return width if width and stable(check, width) >= MIN_CUE_STABILITY else None


def command_effects(trajectories, width, commands):
    outcomes = defaultdict(list)
    for age, old, action, new in trajectories:
        core, cue = divmod(old, width)
        outcomes[cue, action].append((age, core, new//width))
    supported = {}
    for cue in sorted({cue for cue, _ in outcomes}):
        observed = {command: outcomes[cue, command] for command in commands}
        if min(map(len, observed.values())) < MIN_MOVE_SUPPORT:
            continue
        rates = {command: mean(old != new for _, old, new in samples) for command, samples in observed.items()}
        effective = [command for command, rate in rates.items() if rate >= .80]
        if len(effective) == 1 and all(rate <= .20 for command, rate in rates.items() if command not in effective):
            action = effective[0]
            supported[cue] = action, observed[action]
    return supported


def separate_opportunities(training, held):
    supported = {cue: (action, samples) for cue, (action, samples) in training.items()
                 if held.get(cue, (None,))[0] == action}
    earliest = {cue: min(age for age, _, _ in samples) for cue, (_, samples) in supported.items()}
    latest = {cue: max(age for age, _, _ in samples) for cue, (_, samples) in supported.items()}
    order = sorted(supported, key=lambda cue: (earliest[cue], cue))
    gaps = [(earliest[order[index]] - max(latest[cue] for cue in order[:index]), index)
            for index in range(1, len(order))]
    gap, split = max(gaps, default=(0, 0))
    if gap <= 0:
        return (), {}
    early, late = order[:split], order[split:]
    early_end = max(age for cue in early for age, _, _ in held[cue][1])
    late_begin = min(age for cue in late for age, _, _ in held[cue][1])
    if early_end >= late_begin:
        return (), {}
    return tuple((cue, supported[cue][0]) for cue in sorted(early)), {cue: supported[cue] for cue in late}


def additive_moves(training, held, size):
    alternatives = set()
    for columns in range(2, size):
        if size % columns:
            continue
        rows = size//columns

        def shifts(samples):
            return [((after//columns - before//columns) % rows, (after%columns - before%columns) % columns)
                    for _, before, after in samples]

        maps = []
        for cue, (action, samples) in sorted(training.items()):
            trial = shifts(samples)
            check = shifts(held[cue][1])
            offset, appearances = Counter(trial).most_common(1)[0]
            if min(appearances/len(trial), check.count(offset)/len(check)) < MIN_MODEL_MATCH:
                break
            left, right = offset
            table = tuple(((node//columns + left) % rows)*columns + (node%columns + right) % columns
                          for node in range(size))
            maps.append((cue, action, table))
        if len(maps) == len(training):
            alternatives.add(tuple(maps))
    return next(iter(alternatives)) if len(alternatives) == 1 else ()


def distances(moves, target):
    inverse = defaultdict(list)
    for _, _, table in moves:
        for before, after in enumerate(table):
            inverse[after].append(before)
    ranks, agenda = {target: 0}, deque((target,))
    while agenda:
        state = agenda.popleft()
        for before in inverse[state]:
            if before not in ranks:
                ranks[before] = ranks[state] + 1
                agenda.append(before)
    return ranks


def fit(records, commands, idle):
    if len(commands) < 2 or idle not in commands:
        return (), dict(model='unsupported_commands')
    if len(records) != SCOUTS or any(not episode for episode in records):
        return (), dict(model='incomplete_evidence')
    if any(type(reading) is not int or reading < 0 for episode in records for _, old, _, new in episode
           for reading in (old, new)):
        return (), dict(model='unsupported_readout')
    train, check = ([row for path in records[index::2] for row in path] for index in (0, 1))
    width = projected_width(train, check, idle)
    if width is None:
        return (), dict(model='projection_unverified')
    size = 1 + max(max(old, new)//width for _, old, _, new in train)
    if not MIN_STATE_COUNT <= size <= MAX_STATE_COUNT or any(max(old, new)//width >= size for _, old, _, new in check):
        return (), dict(model='state_range_unverified', width=width)
    earlier = command_effects(train, width, commands)
    later = command_effects(check, width, commands)
    early, terminal = separate_opportunities(earlier, later)
    evidence = dict(width=width, early_cues=len(early), terminal_cues=len(terminal), states=size)
    if not early or not terminal:
        return (), dict(evidence, model='opportunities_unverified')
    moves = additive_moves(terminal, later, size)
    if not moves or len(distances(moves, 0)) != size:
        return (), dict(evidence, model='reachability_unverified')
    return (width, early, moves, size, idle), dict(evidence, model='validated')


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        self.representation = self
        self.fallback, self.evidence = reference.fallback, evidence
        model, target = specification
        self.width, early, moves, self.size, self.idle = model
        self.early = dict(early)
        self.controls = {cue: (action, table) for cue, action, table in moves}
        self.distance = distances(moves, target)

    def start(self, observation):
        return observation[0] if self.evidence else observation

    def advance(self, _state, _action, observation):
        return self.start(observation)

    def action(self, observation, _remaining, abort=False):
        if abort:
            return self.fallback
        if type(observation) is not int or not 0 <= observation < self.size*self.width:
            return self.idle
        state, cue = divmod(observation, self.width)
        if cue in self.early:
            return self.early[cue]
        if cue in self.controls and state in self.distance:
            action, table = self.controls[cue]
            if self.distance.get(table[state], self.distance[state]) < self.distance[state]:
                return action
        return self.idle
