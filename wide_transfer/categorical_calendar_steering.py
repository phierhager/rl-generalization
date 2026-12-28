"""Infer a state quotient from neutral interventions and plan over its event calendar."""

from collections import Counter, defaultdict

from wide_transfer import calendar_terminal_steering as planning


TAG = 'categorical_terminal_calendar'
MIN_CHECKED_NEUTRAL = 50


def neutral_partition(records, idle):
    parents, repeated = {}, Counter()

    def root(word):
        parents.setdefault(word, word)
        while word != parents[word]:
            parents[word] = parents[parents[word]]
            word = parents[word]
        return word

    for _, word, command, following in records:
        before, after = root(word), root(following)
        if command == idle:
            parents[after] = before
            if word == following:
                repeated[word] += 1
    anchors = defaultdict(list)
    for word, count in repeated.items():
        if count >= 2:
            anchors[root(word)].append(word)
    return {word: anchors[root(word)][0] for word in parents if len(anchors[root(word)]) == 1}


def neutral_checks(records, chart, idle):
    held = [(chart[word], chart[following]) for _, word, command, following in records
            if command == idle and word in chart and following in chart]
    return len(held), sum(before != after for before, after in held)


def moving_commands(records, chart):
    controls = defaultdict(set)
    for _, word, command, following in records:
        if word in chart and following in chart and chart[word] != chart[following]:
            controls[word].add(command)
    return controls


def fit(histories, commands, idle):
    if not histories or not all(histories) or len({len(history) for history in histories}) != 1:
        return (), dict(model='incomplete_records')
    cohorts = tuple([row for history in histories[offset::2] for row in history] for offset in (0, 1))
    first, second = cohorts
    left, right = (neutral_partition(cohort, idle) for cohort in cohorts)
    left_checked, wrong = neutral_checks(second, left, idle)
    right_checked, mismatch = neutral_checks(first, right, idle)
    common = left.keys() & right.keys()
    agreeing = sum(left[word] == right[word] for word in common)
    proof = dict(left_checked=left_checked, right_checked=right_checked, common_words=len(common),
                 agreeing_words=agreeing, neutral_mismatches=wrong+mismatch)
    if (min(left_checked, right_checked, len(common)) < MIN_CHECKED_NEUTRAL
            or wrong or mismatch or agreeing != len(common)):
        return (), dict(proof, model='projection_unverified')
    joined = neutral_partition(first+second, idle)
    anchors = tuple(dict.fromkeys(joined.values()))
    states = len(anchors)
    if not planning.structure.MIN_STATE_COUNT <= states <= planning.structure.MAX_STATE_COUNT:
        return (), dict(proof, model='state_count', states=states)
    indexes = {word: index for index, word in enumerate(anchors)}
    chart = {word: indexes[anchor] for word, anchor in joined.items()}
    observed, confirmed = (moving_commands(records, chart) for records in cohorts)
    cues = {}
    for word, options in observed.items():
        if len(options) == 1 and options == confirmed.get(word):
            command, = options
            if command in commands and command != idle:
                cues[word] = command
    transitions = defaultdict(dict)
    for _, word, command, following in first+second:
        if cues.get(word) == command and following in chart:
            before, after = chart[word], chart[following]
            if transitions[command].setdefault(before, after) != after:
                return (), dict(proof, model='conflicting_effect', states=states)
    if len(transitions) < 2:
        return (), dict(proof, model='insufficient_directions', states=states, known_words=len(cues))
    controls = tuple((command, command, tuple(table.get(index, planning.MISSING) for index in range(states)))
                     for command, table in sorted(transitions.items()))
    calendar = tuple(tuple(sorted(Counter(cues.get(row[1], idle) for row in clock).items()))
                     for clock in zip(*histories, strict=True))
    schedule = (0, states, idle, controls, calendar)
    public = tuple((word, index, cues.get(word, idle)) for word, index in chart.items())
    return (schedule, public), dict(proof, model='validated', states=states, controls=len(controls),
                                    known_words=len(cues), public_words=len(public))


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        (schedule, public), target = specification
        self.representation = self
        self.fallback, self.idle, self.evidence = reference.fallback, schedule[2], evidence
        self.chart = {word: (state, cue) for word, state, cue in public}
        self.commands = planning.schedule(schedule, target, planning.LOWER)

    def start(self, observation):
        return 0, observation[0] if self.evidence else observation

    def advance(self, context, _action, observation):
        return context[0]+1, observation[0] if self.evidence else observation

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        age, word = context
        if age < len(self.commands) and word in self.chart:
            state, cue = self.chart[word]
            choice = self.commands[age].get(cue)
            if choice is not None and choice[1][state]:
                return choice[0]
        return self.idle
