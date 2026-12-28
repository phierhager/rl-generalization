"""Check pooled clipped inventory effects using independently observed transitions."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from wide_transfer.checked_inventory_readout import Layout


@dataclass(frozen=True)
class Projection:
    stage_period: int
    command_phase: int
    context_period: int
    context_phase: int
    context_command: int

    def key(self, profile, phase, command):
        return ((phase + self.command_phase*command) % self.stage_period,
                (profile + self.context_phase*phase + self.context_command*command) % self.context_period)


@dataclass(frozen=True)
class KnownEffects:
    layout: Layout
    commands: tuple
    specific: dict

    def candidate_effects(self, profile, phase, command):
        return self.specific.get((profile, phase, self.commands.index(command)), ())

    def next_states(self, profile, phase, command, stock, budget, anchor):
        if command == anchor:
            return frozenset(((stock, budget),))
        return frozenset(apply_effect(self.layout, stock, budget, effect)
                         for effect in self.candidate_effects(profile, phase, command))


def apply_effect(layout, stock, budget, effect):
    charge, *acquired = effect
    if charge > budget:
        return stock, budget
    return tuple(min(layout.radix-1, amount+old) for old, amount in zip(stock, acquired, strict=True)), budget-charge


@lru_cache(maxsize=64)
def possible_effects(layout):
    return tuple(product(range(layout.budget+1), *(range(layout.radix) for _ in range(layout.axes))))


@lru_cache(maxsize=32_768)
def effect_mask(chart, prior, later):
    return sum(1 << index for index, effect in enumerate(possible_effects(chart))
               if apply_effect(chart, prior.stock, prior.budget, effect) == (later.stock, later.budget))


def recorded(chart, episodes, commands):
    lookup = {command: index for index, command in enumerate(commands)}
    retrieved = []
    for words, sent, _ in episodes:
        active = [(r, c) for word, c in zip(words[:-1], sent, strict=True)
                  if (r := chart.decode(word)) is not None]
        for (before, action), (after, _) in zip(active[:-1], active[1:], strict=True):
            if after.phase and action in lookup:
                retrieved.append(((before.context, before.phase, lookup[action]), chart, before, after))
    return retrieved


def fragments(rows):
    local = {}
    for key, chart, before, after in rows:
        mask = effect_mask(chart, before, after)
        local[key] = local.get(key, mask) & mask
    return local


def pooled(projection, parts):
    combined = {}
    for roles, possibilities in parts.items():
        key = projection.key(*roles)
        mask = combined.get(key, possibilities) & possibilities
        if not mask:
            return {}
        combined[key] = mask
    return combined


def projections(chart):
    for phase_period in range(1, min(chart.phases + 1, 7)):
        for context_period in range(1, min(2*chart.radix + 1, 7)):
            for phase_effect, context_phase, context_command in product(
                    range(phase_period), range(context_period), range(context_period)):
                yield Projection(phase_period, phase_effect, context_period, context_phase, context_command)


def identify(layout, episodes, commands, anchor, *, complete=True, set_valued=False):
    """Check pooled effects on separate resets and keep unresolved directions out of the scope."""
    active = tuple(command for command in commands if command != anchor)
    half = len(episodes)//2
    first, second = recorded(layout, episodes[:half], active), recorded(layout, episodes[half:], active)
    if not first or not second:
        return None, {}
    left, right = fragments(first), fragments(second)
    if not all(left.values()) or not all(right.values()):
        return None, dict(contradicted=True)
    if any(not (left[role] & right[role]) for role in left.keys() & right.keys()):
        return None, dict(contradicted=True)
    profiles = sorted({roles[0] for roles in left.keys() | right.keys()})
    inventory = tuple(product(profiles, range(layout.phases), range(len(active))))
    proposed, groups = select_projection(layout, first, second, left, right, inventory, complete=complete, set_valued=set_valued)
    if complete and len(proposed) != 1:
        return None, dict(distinct_effect_tables=len(proposed))
    masks = {} if complete else direct_scope(left, right)
    shared = 0
    terminal_forecasts = 0
    if proposed:
        for role, alternatives in zip(inventory, zip(*proposed, strict=True), strict=True):
            if not all(alternatives):
                continue
            union = 0
            for candidate in alternatives:
                union |= candidate
            mask = union & masks.get(role, union)
            if not mask:
                raise ValueError('a projected effect contradicts a directly checked response')
            masks[role] = mask
            shared += 1
            terminal_forecasts += role[1] == layout.phases-1
    scope = {role: tuple(effect for index, effect in enumerate(possible_effects(layout)) if mask >> index & 1)
             for role, mask in masks.items()}
    return KnownEffects(layout, active, scope), dict(projected_groups=groups if proposed else None,
                                                     projected_roles=shared, terminal_roles=terminal_forecasts,
                                                     models=len(proposed), total_roles=len(scope))


def direct_scope(left, right):
    masks = {key: left[key] & right[key] for key in left.keys() & right.keys()}
    if not all(masks.values()):
        raise ValueError('a bounded effect contradicts the independent observation fold')
    return masks


def supported_forecasts(rows, projection, terms, *, set_valued):
    verified = known = 0
    for roles, chart, before, after in rows:
        predicted = terms.get(projection.key(*roles), 0)
        if predicted:
            known += 1
            valid = effect_mask(chart, before, after)
            if not predicted & valid:
                return False
            if set_valued:
                effects = possible_effects(chart)
                size = full_forecast_size(chart, before)
                successors = {apply_effect(chart, before.stock, before.budget, effect)
                              for index, effect in enumerate(effects) if predicted >> index & 1}
                verified += len(successors) <= max(1, size//2)
            else:
                verified += (predicted & valid) == predicted
    return known >= .6*len(rows) and verified >= .9*known


@lru_cache(maxsize=4_096)
def full_forecast_size(chart, before):
    return len({apply_effect(chart, before.stock, before.budget, effect) for effect in possible_effects(chart)})


def select_projection(layout, first, second, left, right, inventory, *, complete, set_valued):
    finalists, smallest = set(), len(inventory)+1
    for proposal in projections(layout):
        current, repeat = (pooled(proposal, parts) for parts in (left, right))
        if not current or not repeat:
            continue
        keys = {proposal.key(*roles) for roles in inventory}
        size = len(keys)
        if size > smallest:
            continue
        if complete and (keys != current.keys() or keys != repeat.keys()):
            continue
        if not all(supported_forecasts(rows, proposal, terms, set_valued=set_valued)
                   for rows, terms in ((second, current),(first, repeat))):
            continue
        agree = {key: current[key] & repeat[key] for key in current.keys() & repeat.keys()}
        if not all(agree.values()):
            continue
        signature = tuple(agree.get(proposal.key(*roles), 0) for roles in inventory)
        if size < smallest:
            smallest, finalists = size, set()
        finalists.add(signature)
    return tuple(sorted(finalists)), smallest
