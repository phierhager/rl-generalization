"""Allocate protected comparisons by evidence about harm the proposed repair changes."""

from collections import Counter
from math import log1p
from random import Random

from wide_transfer.late_veto_stopping_development import ALPHA, evidence


def information_rate(avoided, induced, charged):
    """Growth of the best one-sided sign bet per charged interaction."""
    if min(avoided, induced) < 0 or charged <= 0:
        raise ValueError('provide nonnegative discordance counts and positive interaction cost')
    if avoided <= induced:
        return 0.
    fraction = (avoided - induced) / (avoided + induced)
    loss = induced * log1p(-fraction) if induced else 0.
    return (avoided * log1p(fraction) + loss) / charged


def verify_modes(streams, proposed, schedule, seed, pairs):
    """Compare one fixed mode with predictable mode changes under the same evidence test."""
    if (schedule not in ('fixed', 'balanced', 'adaptive') or proposed not in streams or type(pairs) is not int or pairs < 1
            or any(len(stream) < pairs for stream in streams.values())):
        raise ValueError('supply complete protected streams and a fixed or adaptive pair budget')
    order = list(streams)
    Random(seed).shuffle(order)
    episodes, avoided, induced, charged = Counter(), Counter(), Counter(), Counter()
    selected = []
    for count in range(1, pairs + 1):
        if schedule == 'fixed':
            mode = proposed
        elif schedule == 'balanced' or count <= 4 * len(order) or count % 5 == 0:
            mode = order[(count - 1) % len(order)]
        else:
            mode = max(order, key=lambda name: information_rate(avoided[name] + .5, induced[name] + .5,
                                                                 charged[name] + 90))
        before, after, charge = streams[mode][episodes[mode]]
        episodes[mode] += 1
        avoided[mode] += before and not after
        induced[mode] += after and not before
        charged[mode] += charge
        selected.append(mode)
        wins, losses = sum(avoided.values()), sum(induced.values())
        accepted = evidence(wins, losses) >= 1. / ALPHA
        if accepted or evidence(wins + pairs - count, losses) < 1. / ALPHA:
            break
    return accepted, count, wins, losses, sum(charged.values()), tuple(selected)
