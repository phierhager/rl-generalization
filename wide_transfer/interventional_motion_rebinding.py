"""Recheck the meaning of a released spatial controller's commands."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from wide_transfer import interventional_motion as motion
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.spatial_permutation import perfect_matching
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


CHECKS = (4, 8, 12)


def agrees(rows, geometry, role):
    if len(rows) < 6:
        return False
    turns = dict(geometry.turns)
    supported = False
    for before, after in rows:
        place, heading = geometry.pose(before)
        next_place, next_heading = geometry.pose(after)
        if role in turns:
            if (next_place, next_heading) != (place, (heading+turns[role]) % 4):
                return False
            supported = True
        elif role == geometry.forward:
            if next_heading != heading or next_place-place not in (0, geometry.offsets[heading]):
                return False
            supported |= place != next_place
        elif role == geometry.interact:
            if (place, heading) != (next_place, next_heading):
                return False
            supported |= before != after
        elif role == geometry.idle:
            if before != after:
                return False
            supported = True
        else:
            raise ValueError('the archived motion role was not defined')
    return supported


def binding(folds, geometry, commands):
    roles = geometry.commands()
    if len(roles) > len(commands):
        return None
    edges = np.ones((len(commands), len(commands)), dtype=bool)
    for index, role in enumerate(roles):
        edges[index] = [all(agrees(group[command], geometry, role) for group in folds) for command in commands]
    matching = perfect_matching(edges)
    if matching is None or not (matching.allowed[:len(roles)].sum(axis=1) == 1).all():
        return None
    bound = {role: commands[choice] for role, choice in zip(roles, matching.indices[:len(roles)], strict=True)}
    return replace(geometry, turns=tuple(sorted((bound[c], shift) for c, shift in geometry.turns)),
                   forward=bound[geometry.forward], interact=bound.get(geometry.interact), idle=bound.get(geometry.idle))


def rebind(world, reference, capability, deadline, seed, floor, score, archived, *, reset=authenticated_reset):
    """Return a replacement only after independent protected folds agree on each changed command."""
    start = world.spent
    (_, mode, raw_geometry, raw_fields, targets), _ = archived[0]
    geometry = motion.Geometry(*raw_geometry)
    fields = tuple(motion.Field(*code) if code else None for code in raw_fields)
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = capability.catalogue.ordinary
    commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    folds = (defaultdict(list), defaultdict(list))
    if not commands:
        return None, 'complete', 0
    actor = DeadlineController(motion.Uniform(commands, reference.fallback, f'warm-pose:{seed}'))
    try:
        for count in range(1, CHECKS[-1]+1):
            if world.spent+world.interface.horizon+1 > deadline:
                break
            episode, raw, _, verified = reset(world, checked, actor, ordinary, floor, score)
            if not verified or raw < floor:
                return None, 'mode_mismatch' if not verified else 'ordinary_loss', world.spent-start
            for before, command, after in motion.transitions(episode):
                folds[(count-1) % 2][command].append((before, after))
            if count in CHECKS:
                updated = binding(folds, geometry, commands)
                if updated is not None:
                    return motion.encoding(updated, fields, targets, mode), 'complete', world.spent-start
    except EnvelopeBreach:
        return None, 'mode_mismatch', world.spent-start
    return None, 'complete', world.spent-start
