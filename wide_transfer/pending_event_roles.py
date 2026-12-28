"""Propose controllers from public conservation of pending events."""

from collections import Counter
from itertools import combinations, permutations, product


MAX_READINGS = 7
MAX_GROUP = 3
MIN_REQUESTS = 2
MAX_PROGRAMS = 12


def roles(histories):
    """Find producer/consumer groups that balance in every complete history."""
    if not histories:
        return ()
    counts = [Counter(history) for history in histories]
    pooled = sum(counts,Counter())
    size = sum(pooled.values())
    events = [token for token,count in pooled.items() if 2*count<size and
              sum(token in local for local in counts)*2>=len(histories)]
    tokens = tuple(sorted(events,key=lambda token:(-pooled[token],token))[:MAX_READINGS])
    by_roster = {}
    for width in range(1, min(MAX_GROUP,len(tokens))+1):
        for group in combinations(tokens,width):
            roster = tuple(sum(record[token] for token in group) for record in counts)
            if min(roster)>=MIN_REQUESTS:
                by_roster.setdefault(roster,[]).append(tuple(sorted(group)))

    def balance(history, issues, requests):
        outstanding = 0
        for token in history:
            outstanding += (token in issues)-(token in requests)
            if outstanding<0:
                return False
        return outstanding==0

    ranked = []
    for rosters, groups in by_roster.items():
        for issues, requests in permutations(groups,2):
            if set(issues).isdisjoint(requests) and all(balance(history,issues,requests) for history in histories):
                ranked.append((len(issues)+len(requests),-sum(rosters),issues,requests))
    return tuple((issues,requests) for _,_,issues,requests in sorted(ranked))


def candidate_bank(histories, actions, *, ordered):
    """Use identical acquired event roles and command assignments in both banks."""
    operators = ('first','last') if ordered else ('smallest','largest')
    for issues, requests in roles(histories):
        for mapping, operator in product(permutations(actions,len(issues)),operators):
            yield issues,requests,tuple(zip(issues,mapping,strict=True)),operator


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, candidate, evidence):
        self.reference, self.representation = reference,self
        self.fallback, self.evidence = reference.fallback,evidence
        self.issues,self.requests,mapping,self.operator = candidate
        self.mapping = dict(mapping)

    def start(self, observation):
        token = observation[0] if self.evidence else observation
        return token,(),self.reference.representation.start(token)

    def selected(self, pending):
        if self.operator=='first':
            return 0
        if self.operator=='last':
            return len(pending)-1
        key = min if self.operator=='smallest' else max
        return pending.index(key(pending))

    def advance(self, state, action, observation):
        token,pending,reference = state
        if token in self.issues:
            pending = (*pending,token)
        elif token in self.requests and pending:
            index = self.selected(pending)
            pending = (*pending[:index],*pending[index+1:])
        token = observation[0] if self.evidence else observation
        return token,pending,self.reference.representation.advance(reference,action,token)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        token,pending,reference = state
        if token in self.requests and pending:
            return self.mapping[pending[self.selected(pending)]]
        return self.reference.action(reference,remaining)
