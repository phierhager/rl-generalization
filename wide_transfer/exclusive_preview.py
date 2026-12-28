"""Build compatible commitments from independently checked public previews."""

from itertools import permutations

from wide_transfer.relational_preview import MAX_RADIX, split_reports


MAX_PROGRAMS = 48
MAX_FIELD_RADIX = 36
MAX_GAIN_RADIX = 16
INTERVAL, ASSIGNMENT = 'interval_occupancy', 'exclusive_assignment'
RETREAT = -1


def decode(previews, schema, field_radix, gain_radix, origin):
    payload_size = gain_radix**2 if schema == ASSIGNMENT else gain_radix
    width = field_radix**2 * payload_size
    result = []
    for index, token in enumerate(previews):
        item, payload = divmod(token - origin, width)
        pair, gains = divmod(payload, payload_size)
        left, right = divmod(pair, field_radix)
        if item != index:
            return ()
        if schema == ASSIGNMENT:
            first, second = divmod(gains, gain_radix)
            if not first or not second or left == right:
                return ()
            result.append((left, right, first, second))
        else:
            if not gains or left >= right:
                return ()
            result.append((left, right, gains))
    return tuple(result)


def label_origins(previews, width):
    low = max(token - (index + 1) * width + 1 for row in previews for index, token in enumerate(row))
    high = min(token - index * width for row in previews for index, token in enumerate(row))
    return low, high


def decoders(previews):
    fit, validate = previews[::2], previews[1::2]
    if not validate or not 2 <= len(previews[0]) <= MAX_RADIX:
        return
    count = len(previews[0])
    words = {word for row in fit for word in row}
    seen = set()
    for gain_radix in range(4, MAX_GAIN_RADIX + 1):
        missing = set(range(gain_radix)) - {word % gain_radix for word in words}
        if len(missing) != 1:
            continue
        residue, = missing
        shapes = ((ASSIGNMENT, count), *((INTERVAL, radix) for radix in range(count, MAX_FIELD_RADIX + 1)))
        for schema, field_radix in shapes:
            width = field_radix**2 * gain_radix**(2 if schema == ASSIGNMENT else 1)
            low, high = label_origins(fit, width)
            for origin in range(low + (residue - low) % gain_radix, high + 1, gain_radix):
                fields = schema, field_radix, gain_radix, origin
                fitting = tuple(decode(row, *fields) for row in fit)
                if not all(fitting):
                    continue
                if schema == INTERVAL and min(entry[0] for row in fitting for entry in row) != 0:
                    continue
                checking = tuple(decode(row, *fields) for row in validate)
                if not all(checking):
                    continue
                evidence = schema, fitting, checking
                if evidence not in seen:
                    seen.add(evidence)
                    yield fields


def candidate_bank(histories, commands, *, ordered):
    reports = split_reports(histories)
    if reports is None:
        return
    idle, requests, previews = reports
    for fields in decoders(previews):
        if fields[0] == ASSIGNMENT:
            bindings = permutations(commands, 2)
        else:
            bindings = ((command, RETREAT) for command in commands)
        for binding in bindings:
            yield idle, requests, fields, binding, ordered


def choices(catalog, schema, binding):
    first, second = binding
    if schema == ASSIGNMENT:
        return tuple(((1 << left, low, first), (1 << right, high, second)) for left, right, low, high in catalog)
    return tuple(((0, 0, RETREAT), (((1 << right) - 1) ^ ((1 << left) - 1), gain, first))
                 for left, right, gain in catalog)


def greedy(groups):
    chosen, used = {}, 0
    ranked = sorted((-gain, item, command, resource) for item, options in enumerate(groups)
                    for resource, gain, command in options if resource)
    for _, item, command, resource in ranked:
        if item not in chosen and not used & resource:
            chosen[item], used = command, used | resource
    return tuple(chosen.get(item, RETREAT) for item in range(len(groups)))


def optimal(groups):
    states = {0: (0, ())}
    for group in groups:
        successors = {}
        for used, (total, plan) in states.items():
            for resource, gain, command in group:
                if used & resource:
                    continue
                occupied = used | resource
                candidate = total + gain, (*plan, command)
                successors[occupied] = max(successors.get(occupied, (-1, ())), candidate)
        states = successors
    return max(states.values(), default=(0, ()))[1]


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, program, evidence):
        self.reference, self.representation = reference, self
        self.fallback, self.evidence = reference.fallback, evidence
        self.idle, requests, self.fields, self.binding, self.composed = program
        self.requests = {reading: index for index, reading in enumerate(requests)}

    def start(self, observation):
        reading = observation[0] if self.evidence else observation
        return reading, (), (), self.reference.representation.start(reading)

    def advance(self, state, action, observation):
        previous, previews, plan, reference = state
        reading = observation[0] if self.evidence else observation
        if previous != self.idle and previous not in self.requests:
            previews = (*previews, previous)
            if len(previews) == len(self.requests):
                catalog = decode(previews, *self.fields)
                if catalog:
                    solve = optimal if self.composed else greedy
                    plan = solve(choices(catalog, self.fields[0], self.binding))
            elif len(previews) > len(self.requests):
                plan = ()
        return reading, previews, plan, self.reference.representation.advance(reference, action, reading)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        reading, _, plan, reference = state
        if plan and reading in self.requests:
            command = plan[self.requests[reading]]
            if command != RETREAT:
                return command
        return self.reference.action(reference, remaining)
