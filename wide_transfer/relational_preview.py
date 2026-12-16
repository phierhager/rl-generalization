"""Propose reversible public fields for an irreversible pair allocation."""

from collections import Counter
from itertools import permutations


MAX_PROGRAMS = 12
MAX_RADIX = 16


def split_reports(histories):
    """Find fields previewed before a fixed catalogue of requests."""
    pooled = Counter(token for history in histories for token in history)
    if not pooled:
        return None
    idle,size = pooled.most_common(1)[0]
    if 2*size<=sum(pooled.values()):
        return None
    streams = [tuple(token for token in history if token!=idle) for history in histories]
    sizes = {len(stream) for stream in streams}
    if len(sizes)!=1:
        return None
    total, = sizes
    if total%2 or not 2<=total//2<=MAX_RADIX:
        return None
    count = total//2
    requests = tuple(sorted(streams[0][count:]))
    if len(set(requests))!=count or any(tuple(sorted(stream[count:]))!=requests for stream in streams):
        return None
    return idle,requests,tuple(stream[:count] for stream in streams)


def catalog(previews, radix, origin):
    entries = []
    for index,token in enumerate(previews):
        label,fields = divmod(token-origin,radix**2)
        mate,value = divmod(fields,radix)
        if label!=index or mate==index or mate>=len(previews):
            return ()
        entries.append((mate,value))
    if any(entries[other][0]!=label for label,(other,_) in enumerate(entries)):
        return ()
    return tuple(entries)


def decoders(previews, count):
    fit,check = previews[::2],previews[1::2]
    if not check:
        return
    tried = set()
    for radix in range(count,MAX_RADIX+1):
        width = radix**2
        lowest = max(token-(index+1)*width+1 for row in fit for index,token in enumerate(row))
        highest = min(token-index*width for row in fit for index,token in enumerate(row))
        for origin in range(lowest,highest+1):
            fitted = tuple(catalog(row,radix,origin) for row in fit)
            if not all(fitted):
                continue
            checks = tuple(catalog(row,radix,origin) for row in check)
            if not all(checks):
                continue
            relations = tuple(tuple((mate,(value,label)>(entry[mate][1],mate))
                                    for label,(mate,value) in enumerate(entry)) for entry in (*fitted,*checks))
            if relations not in tried:
                tried.add(relations)
                yield radix,origin


def candidate_bank(histories, actions, *, ordered):
    parsed = split_reports(histories)
    if parsed is None:
        return
    idle,requests,previews = parsed
    for radix,origin in decoders(previews,len(requests)):
        for first,second in permutations(actions,2):
            yield idle,requests,radix,origin,first,second,ordered


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, candidate, evidence):
        self.reference, self.representation = reference,self
        self.fallback,self.evidence = reference.fallback,evidence
        self.idle,requests,self.radix,self.origin,self.first,self.second,self.values = candidate
        self.requests = {token:index for index,token in enumerate(requests)}

    def start(self, observation):
        token = observation[0] if self.evidence else observation
        return token,(),(),self.reference.representation.start(token)

    def advance(self, state, action, observation):
        token,previews,roles,policy = state
        if token!=self.idle and token not in self.requests:
            previews = (*previews,token)
            if len(previews)==len(self.requests):
                roles = catalog(previews,self.radix,self.origin)
            elif len(previews)>len(self.requests):
                roles = ()
        token = observation[0] if self.evidence else observation
        return token,previews,roles,self.reference.representation.advance(policy,action,token)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        token,_previews,roles,policy = state
        if token in self.requests and roles:
            label = self.requests[token]
            mate,value = roles[label]
            higher = (value,label)>(roles[mate][1],mate) if self.values else label>mate
            return self.first if higher else self.second
        return self.reference.action(policy,remaining)
