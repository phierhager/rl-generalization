"""Find edited event packets and propose a checked running memory."""

from collections import Counter
from itertools import combinations, permutations


MAX_PROGRAMS = 12


def packet_roles(histories):
    """Find repeated requests and data/edit roles with a consistent order."""
    counts = [Counter(trace) for trace in histories]
    pooled = sum(counts, Counter())
    if not pooled:
        return ()
    idle, occurrences = pooled.most_common(1)[0]
    if occurrences * 2 <= sum(pooled.values()):
        return ()
    markers = set(pooled) - {idle}
    if not 3 <= len(markers) <= 4:
        return ()

    def packets(trace, request):
        gathered, block = [], []
        for token in trace:
            if token == request:
                gathered.append(tuple(block))
                block.clear()
            elif token != idle:
                block.append(token)
        return tuple(gathered) if not block else ()

    candidates = []
    for request in sorted(markers):
        requests = {row[request] for row in counts}
        if len(requests) != 1 or min(requests) < 2:
            continue
        segments = [packets(trace, request) for trace in histories]
        if not all(segments):
            continue
        segments = tuple(block for trial in segments for block in trial)
        for data in combinations(sorted(markers - {request}), 2):
            leftover = markers - {request, *data}
            if len(leftover) > 1:
                continue
            erase = next(iter(leftover), None)
            strokes = (block[:-1] if block and block[-1] == erase else block for block in segments)
            if all(len(block) >= 2 and all(token in data for token in block) for block in strokes):
                candidates.append((idle, request, data, erase))
    return tuple(candidates)


def candidate_bank(histories, commands, *, ordered):
    for idle, request, data, erase in packet_roles(histories):
        for left, right in permutations(commands, 2):
            for reverse in (False, True):
                yield idle, request, data, erase, (left, right), reverse, ordered


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, candidate, evidence):
        self.reference, self.representation = reference, self
        self.evidence, self.fallback = evidence, reference.fallback
        self.idle, self.request, self.data, self.erase, self.commands, self.reverse, self.checked_edit = candidate

    @staticmethod
    def checksum(carry, bits):
        return carry ^ (sum(bits) % 2)

    def start(self, observation):
        token = observation[0] if self.evidence else observation
        return token, 0, (), False, True, self.reference.representation.start(token)

    def advance(self, state, action, observation):
        token, carry, bits, edited, valid, baseline = state
        if token in self.data:
            valid = valid and not edited
            bits = (*bits, self.data.index(token) ^ self.reverse)
        elif token == self.erase:
            valid = valid and not edited and len(bits) >= 2
            edited = True
            if self.checked_edit:
                bits = bits[:-1]
        elif token == self.request:
            valid = valid and (edited or len(bits) >= 2)
            carry = self.checksum(carry, bits)
            bits, edited = (), False
        elif token != self.idle:
            valid = False
        token = observation[0] if self.evidence else observation
        baseline = self.reference.representation.advance(baseline, action, token)
        return token, carry, bits, edited, valid, baseline

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        token, carry, bits, edited, valid, baseline = state
        if valid and token == self.request and (edited or len(bits) >= 2):
            return self.commands[self.checksum(carry, bits)]
        return self.reference.action(baseline, remaining)
