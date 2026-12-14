"""Revalidate a capture goal in a newly checked coordinate chart."""

from dataclasses import astuple, dataclass
from statistics import mean

import numpy as np

from wide_transfer import cyclic_motion as periods
from wide_transfer import history_reachable_capture as current
from wide_transfer import motion_target_geometry as settled
from wide_transfer import packed_motion_recoding as packing
from wide_transfer import reachable_capture as transient


@dataclass(frozen=True)
class Archive:
    layout: periods.Calendar
    chart: tuple
    count: int
    rules: tuple
    spent: int = 0


def relevant_goal(archive):
    tag, _, payload = archive.rules[0][0]
    bindings = dict(payload[2])
    codec = packing.Affine(*archive.chart[8:])
    ordering = sorted(archive.layout.cues, key=lambda cue: int(codec.decode(np.asarray(cue))))
    if tag == transient.TAG:
        return payload[3], tuple(bindings[cue] for cue in ordering)
    return settled.Feedback(archive.chart).targets, tuple(bindings[cue][1] for cue in ordering)


def recheck(trials, reference, plan, count, model, coordinates, archive, mapping):
    if archive.count != count or len(archive.layout.cues) != len(plan.cues):
        return ()
    targets, goal = relevant_goal(archive)
    moved = tuple(map(tuple, mapping.move(targets).tolist()))
    codec = coordinates.chart.axis.encoding
    ordered = sorted(plan.cues, key=lambda cue: int(codec.decode(np.asarray(cue))))
    threshold = trials.floor + .80 * (1. - trials.floor)
    for values in (goal, goal[::-1]):
        if not trials.clean or trials.available() < 6:
            return ()
        bindings = tuple(zip(ordered, values, strict=True))
        actor = astuple(plan), model, bindings, moved, astuple(coordinates)
        candidate = (((current.TAG, 'cue', actor), ()),)
        controller = current.restore(reference, trials.span - 1, candidate, evidence=True)
        first = trials.sample(controller, 'transported_motion_goal')
        if first is not None and first[1] >= threshold:
            more = trials.gather(controller, 5, 'transported_motion_check')
            if len(more) == 5 and mean((first[1], *(value for _, value in more))) >= threshold:
                return candidate
    return ()
