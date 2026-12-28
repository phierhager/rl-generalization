"""Complete a feedback bank using response pairs recurring in rewarded resets."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

from wide_transfer import coherent_context_screen as screen


BASE_BANK = screen.plan_bank
MAX_COMPONENTS = 3
MIN_SHARE = .60


@dataclass(frozen=True)
class PairEvidence:
    token: int
    commands: tuple
    resets: int
    contexts: int
    share: float


def repeated_pairs(discovery):
    """Use two-visit response pairs identifiable in different rewarded starts."""
    evidence = defaultdict(lambda: defaultdict(list))
    for row in discovery:
        plan = dict(row.plan)
        for (token, phase), first in row.plan:
            if phase == 0 and (token, 1) in plan:
                pair = tuple(sorted((first, plan[token, 1])))
                evidence[token][pair].append(row.context)
    supported = []
    for token, pairs in evidence.items():
        pair = min(pairs, key=lambda option: (-len(pairs[option]), -len(set(pairs[option])), option))
        starts = pairs[pair]
        share = len(starts)/sum(map(len,pairs.values()))
        if pair[0] != pair[1] and len(set(starts)) >= 2 and share >= MIN_SHARE:
            supported.append(PairEvidence(token, pair, len(starts), len(set(starts)), share))
    return tuple(sorted(supported, key=lambda item: (-item.share, -item.contexts, -item.resets, item.token))[:MAX_COMPONENTS])


def compose(anchor, components, signs):
    plan = dict(anchor)
    for component, flip in zip(components, signs, strict=True):
        token, pair = component.token, component.commands
        first = plan.get((token, 0))
        natural = pair.index(first) if first in pair else 0
        orientation = natural ^ flip
        plan[token, 0], plan[token, 1] = pair[orientation], pair[1-orientation]
    return tuple(sorted(plan.items()))


def bank(discovery, commands):
    prior = BASE_BANK(discovery, commands)
    components = repeated_pairs(discovery)
    if not prior or not components:
        return prior
    recombined = [compose(prior[0], components, signs) for signs in product((0,1), repeat=len(components))]
    return tuple(dict.fromkeys((prior[0], *recombined, *prior[1:])))[:screen.MAX_PLANS]
