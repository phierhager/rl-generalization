"""Identify decision-relevant contrasts from anchored local transfer bounds."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Restriction:
    source: object
    target: object
    maximum_difference: Fraction
    evidence: str


@dataclass(frozen=True)
class Contrast:
    lower: Fraction
    upper: Fraction
    lower_path: tuple[Restriction, ...]
    upper_path: tuple[Restriction, ...]


class InconsistentEvidence(ValueError):
    def __init__(self, cycle):
        super().__init__('the named local contrasts and transfer restrictions are inconsistent')
        self.cycle = cycle


def _rational(value):
    return Fraction(str(value)) if isinstance(value, float) else Fraction(value)


def _paths(adjacency, nodes, reverse=False):
    distances, previous = {None: Fraction(0)}, {}
    for _ in range(len(nodes) + 1):
        updated = False
        for edge in adjacency:
            begin, end = (edge.target, edge.source) if reverse else (edge.source, edge.target)
            if begin not in distances:
                continue
            bound = distances[begin] + edge.maximum_difference
            if end not in distances or bound < distances[end]:
                distances[end], previous[end] = bound, (begin, edge)
                vertex, updated = end, True
        if not updated:
            break
    else:
        for _ in range(len(nodes) + 1):
            vertex = previous[vertex][0]
        first, cycle = vertex, []
        while not cycle or vertex != first:
            vertex, constraint = previous[vertex]
            cycle.append(constraint)
        raise InconsistentEvidence(tuple(cycle if reverse else reversed(cycle)))

    out = {}
    for vertex in nodes:
        current, path = vertex, []
        while current is not None:
            current, edge = previous[current]
            path.append(edge)
        out[vertex] = distances[vertex], tuple(path if reverse else reversed(path))
    return out


def identify(contexts, anchors, links, *, limits=(-1, 1)):
    """Return sharp simultaneous intervals under supplied difference constraints.

    Anchors map observed contexts to simultaneous confidence intervals. Each
    link is (source, target, lower, upper), constraining target minus source.
    Contexts can have no directly measured outcome. The universal range
    covers those with no validated transfer path. The returned paths show
    which observations and structural restrictions support each endpoint.
    """
    nodes = tuple(contexts)
    low, high = map(_rational, limits)
    if not nodes or None in nodes or len(nodes) != len(set(nodes)) or low > high or not set(anchors) <= set(nodes):
        raise ValueError('provide distinct named contexts, valid bounds and matching anchors')
    edges = []

    def constrain(source, target, lower, upper, evidence):
        lower, upper = _rational(lower), _rational(upper)
        if lower > upper:
            raise ValueError('each supplied interval must be ordered')
        edges.extend((Restriction(source, target, upper, evidence), Restriction(target, source, -lower, evidence)))

    for context in nodes:
        constrain(None, context, low, high, 'universal range')
    for context, interval in anchors.items():
        constrain(None, context, *interval, 'direct evidence')
    for source, target, lower, upper in links:
        if source not in nodes or target not in nodes:
            raise ValueError('a transfer link must join declared contexts')
        constrain(source, target, lower, upper, 'local transfer')
    forward, backward = _paths(edges, nodes), _paths(edges, nodes, reverse=True)
    return {context: Contrast(-backward[context][0], forward[context][0],
                              backward[context][1], forward[context][1]) for context in nodes}


def gain_bounds(bounds, exposure):
    """Combine jointly attainable endpoints for a common prefix reach law."""
    weights = {context: _rational(weight) for context, weight in exposure.items()}
    if not set(weights) <= set(bounds) or any(weight < 0 for weight in weights.values()) or sum(weights.values()) > 1:
        raise ValueError('provide nonnegative reach probabilities on identified contexts')
    return tuple(sum((weight * getattr(bounds[context], endpoint) for context, weight in weights.items()), Fraction(0))
                 for endpoint in ('lower', 'upper'))
