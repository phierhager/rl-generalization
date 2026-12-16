"""Order a few protected queries by their distance from a previously admitted frame policy."""

from collections import defaultdict


def align(earlier, current):
    if earlier.consuming != current.consuming or tuple(map(len, earlier.slots)) != tuple(map(len, current.slots)):
        return None
    words = {}
    for before, after in zip(earlier.slots, current.slots, strict=True):
        common = set(before) & set(after)
        words.update((word, word) for word in common)
        words.update(zip(sorted(set(before) - common), sorted(set(after) - common), strict=True))
    return words


def partition(choices):
    by_command = defaultdict(set)
    for context, command in choices.items():
        by_command[command].add(context)
    return frozenset(frozenset(contexts) for contexts in by_command.values())


def priority(frame, anchor, programs, toggles):
    if anchor is None:
        return {}
    earlier, program = anchor
    words = align(earlier, frame)
    if words is None:
        return {}
    carried = {tuple(words[word] for word in context): command for context, command in program.rule}
    previous_commands = set(carried.values())
    previous_partition = partition(carried)
    distances = {}
    for index, candidate in enumerate(programs):
        choices = dict(candidate.rule)
        action_edit = set(choices.values()) != previous_commands
        assignment_edit = sum(choices.get(context) != command for context, command in carried.items())
        order_edit = candidate.mode != program.mode
        if frame.consuming:
            distances[index] = action_edit, assignment_edit, order_edit
        else:
            subset_edit = partition(choices) != previous_partition
            state_edit = (candidate.mode in toggles) != (program.mode in toggles)
            distances[index] = subset_edit, action_edit, state_edit, order_edit, assignment_edit
    return distances


class PrioritizedQueries:
    def __init__(self, base, distances, record):
        self.base, self.distances, self.record = base, distances, record
        self.turn = 0
        self.queried = base.queried

    def query(self):
        guided = self.turn % 2 == 0
        self.turn += 1
        if guided:
            available = [i for i in self.base.order() if not self.queried[self.base.programs[i]]]
            if available:
                index = min(available, key=self.distances.__getitem__)
                program = self.base.programs[index]
                self.record(program)
                return program
        return self.base.query()

    def observe(self, history, program=None):
        self.base.observe(history, program)

    def nominate(self, floor):
        return self.base.nominate(floor)
