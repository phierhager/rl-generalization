"""Consider shorter memory after a replicated change within the sensing history."""

from collections import Counter
from statistics import mean
from unittest.mock import patch

from wide_transfer import checked_signal_window_rebinding_service as reuse


windows, signal = reuse.windows, reuse.signal
END_READINGS = 7
MINIMUM_FOLD_SWITCH = .25


def switched(history):
    if len(history) < 2 * END_READINGS:
        return False
    first = Counter(history[:END_READINGS]).most_common(1)[0]
    last = Counter(history[-END_READINGS:]).most_common(1)[0]
    return first[0] != last[0] and min(first[1], last[1]) >= signal.STABILITY * END_READINGS


def examine(passive, channels, reference, cap):
    landmarks = signal.landmarks(passive[0]) if passive is not None else None
    if landmarks is None or len(channels) != 3:
        return None
    idle, request = landmarks
    commands = tuple(sorted(set(cap.allowed_commands) - set(passive[1].ravel()) - {reference.fallback}))
    frames = []
    for channel, observed in channels.items():
        histories = [windows.sequence(words, idle, request) for words in observed[0]]
        labels, stability = windows.assess_channel(histories)
        if not labels or stability < .75:
            continue
        changes = [switched(history) for history in histories]
        rate = min(mean(changes[::2]), mean(changes[1::2]))
        if rate >= MINIMUM_FOLD_SWITCH:
            frames.append((rate, stability, channel, labels))
    if not frames:
        return None
    _, _, channel, labels = max(frames)
    return request, idle, channel, labels, commands


def train(trials, reference, cap, seed, archive, accelerated):
    needed = 3 * signal.SURVEY + windows.FIT + windows.SCREEN
    if archive or trials.available() < needed:
        return reuse.previous.LEGACY_TRAIN(trials, reference, cap, seed, archive, accelerated)
    passive, channels = None, {}
    gather = signal.evidence.gather

    def capture(source, actor, count, stage):
        nonlocal passive
        result = gather(source, actor, count, stage)
        if stage == 'asynchronous_reference':
            passive = result
        elif stage == 'asynchronous_single_channel' and result is not None:
            channels[actor.command] = result
        return result

    with patch.object(signal.evidence, 'gather', capture):
        old_frame = signal.survey(trials, reference, cap)
    if not trials.clean:
        return (), 'scope_failed', False
    short_frame = examine(passive, channels, reference, cap)
    if short_frame is None:
        rules, details = signal.learn(trials, reference, old_frame, seed, True)
        return rules, details['goal'], False
    return reuse.choose(trials, reference, short_frame, seed)
