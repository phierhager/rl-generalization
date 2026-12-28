"""Check whether complete operating replies identify a change in command roles."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import completed_window_marker_repair as markers


FRAME, WATCH, REBIND = ARMS = 'checked_frame_repair', 'checked_command_watch', 'checked_command_rebind'
NAMESPACE = 'disclosed-completed-window-command-roles'
ALARM = 'complete_reply_command_roles_changed'
monitor, reader, archive = markers.monitor, markers.reader, markers.archive


def observations(actor, episode):
    """Keep only complete windows for probes that were executed."""
    evidence = [Counter() for _ in actor.commands]
    state = actor.start(episode.observation)
    issued = set()
    for _, action, outcome in episode.trace:
        if state.word == actor.anchor:
            issued.clear()
        if state.offset is not None and state.word != actor.request:
            source, offset = divmod(state.offset, reader.SPACING)
            if source < len(actor.commands) and not offset and action == actor.commands[source]:
                issued.add(source)
        reports = actor.reports(state)
        if reports is not None:
            for source, (lag, word) in enumerate(reports):
                if lag > 0 and source in issued:
                    evidence[source][word] += 1
        state = actor.advance(state, action, outcome.observation)
    return tuple(evidence)


def signature(episodes):
    """Require repeatable singleton responses and at most one silent command."""
    totals = [first + second for first, second in zip(*episodes, strict=True)]
    if any(len(counts) > 1 or counts and sum(counts.values()) < 2 for counts in totals):
        return None
    words = tuple(next(iter(counts), None) for counts in totals)
    return words if len(set(words)) == len(words) else None


def fingerprint(actor):
    return (actor.anchor, actor.request, tuple(sorted(actor.passive))), actor.commands, actor.layout


class CommandEvidence:
    def __init__(self, counters):
        self.counters = counters
        self.actor = self.previous = self.proposed = self.handoff = None
        self.episodes = deque(maxlen=2)

    def observe(self, actor, episode):
        if actor is not self.actor:
            self.actor = actor
            self.previous = None
            self.episodes.clear()
        self.proposed = None
        self.episodes.append(observations(actor, episode))
        if len(self.episodes) != 2 or (observed := signature(self.episodes)) is None:
            return
        if self.previous is None:
            self.previous = observed
            return
        if observed == self.previous or set(observed) != set(self.previous):
            return
        moved = [index for index, word in enumerate(observed) if word is not None and word != self.previous[index]]
        if all(any(episode[index][observed[index]] for index in moved) for episode in self.episodes):
            self.proposed = tuple(actor.commands[observed.index(word)] for word in self.previous)
            self.counters['permutation_evidence'] += 1


def renewal_type(frame_counts, roles):
    class Renewal(monitor.monitored_renewal(frame_counts)):
        def pair_wrapper(self, pair):
            parent = super().pair_wrapper(pair)

            def inspect(native, checked, baseline, policy, mode, order, score, floor):
                result = parent(native, checked, baseline, policy, mode, order, score, floor)
                episode, _, reference, _, receipts = result
                actor = getattr(policy, 'base', None)
                roles.proposed = None
                if (isinstance(actor, reader.Reader) and episode is not None and reference is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)
                        and len(episode.trace) >= checked.interface.horizon - 1 and episode.trace[-1][2].done
                        and not self.unmatched_frame):
                    roles.observe(actor, episode)
                return result

            return inspect

        def watch_type(self, watch):
            parent, world = super().watch_type(watch), self.world

            class Watch(parent):
                def alarm(self, candidate, baseline):
                    cause = super().alarm(candidate, baseline)
                    if cause is None and roles.proposed is not None:
                        roles.handoff = world.spent, fingerprint(roles.actor), roles.proposed
                        roles.counters['permutation_alarms'] += 1
                        roles.proposed = None
                        return ALARM
                    return cause

            return Watch

    return Renewal


def reassign(trials, reference, capability, archive_data, old, order):
    _, gain = archive_data
    old_frame, commands, layout = old
    paths = reader.prior.prior.probe.gather(trials, reference, markers.PREVIEW, 'command_roles_reference')
    frame = reader.prior.prior.cadence.boundaries(paths[0]) if paths else None
    if frame is None or (*frame[:2], tuple(sorted(frame[2]))) != old_frame:
        return ()
    if set(reader.commands_from(paths, reference, capability)) != set(commands):
        return ()
    source = layout[0]
    omitted = reader.Reader(reference, old_frame, order, omit=source)
    samples = reader.prior.prior.probe.gather(trials, omitted, markers.OMISSION, 'command_role_omission')
    if samples is None or not reader.silence(samples[0], old_frame, source):
        return ()
    policy = (((markers.live.TAG, True, (old_frame, order, layout)), ()),)
    candidate = markers.live.restore(reference, trials.span - 1, policy)
    tested = trials.gather(candidate, markers.SCREEN, 'independent_command_role_return')
    threshold = max(markers.live.RETAINED * gain, markers.live.MIN_GAIN * (1. - trials.floor))
    return policy if (len(tested) == markers.SCREEN
                      and mean(raw for _, raw in tested) - trials.floor >= threshold) else ()


def fast_candidate(trials, reference, capability, seed, prior, telemetry, *, base, roles):
    hint, roles.handoff = roles.handoff, None
    if hint is not None:
        observed, old, order = hint
        if (observed == trials.start and old == prior[0][0][0][2]
                and trials.available() >= archive.MINIMUM + markers.PREVIEW + markers.OMISSION + markers.SCREEN):
            spent = trials.world.spent
            roles.counters['permutation_attempts'] += 1
            policy = reassign(trials, reference, capability, prior, old, order)
            roles.counters['permutation_charge'] += trials.world.spent - spent
            roles.counters['permutation_nominations'] += bool(policy)
            if policy or not trials.clean:
                return policy
    return base(trials, reference, capability, seed, prior, telemetry)


@contextmanager
def checked_recovery(*, watch_commands, repair_frame, repair_commands):
    frame = dict(completed_window_checks=0, contradictions=0, frame_alarms=0)
    marker_stats = dict(marker_attempts=0, marker_nominations=0, marker_charge=0)
    counts = dict(permutation_evidence=0, permutation_alarms=0, permutation_attempts=0,
                  permutation_nominations=0, permutation_charge=0)
    roles = CommandEvidence(counts)
    renewal = renewal_type(frame, roles) if watch_commands else monitor.monitored_renewal(frame)
    candidate = (partial(markers.fast_candidate, observations=frame, counters=marker_stats)
                 if repair_frame else markers.BASE_FAST)
    if repair_commands:
        candidate = partial(fast_candidate, base=candidate, roles=roles)
    with (patch.object(monitor.runtime, 'PressureMemoryRenewal', renewal),
          patch.object(archive, 'fast_candidate', candidate)):
        yield frame, marker_stats, counts


def compare(identity):
    family, law, draw = identity
    shared, rows = None, []
    for arm in ARMS:
        with checked_recovery(watch_commands=arm != FRAME, repair_frame=True, repair_commands=arm == REBIND) as telemetry:
            result = monitor.portfolio.run(monitor.PANELS[family], identity, monitor.portfolio.REBIND, NAMESPACE)
        outcome, = result.pop('arms').values()
        if shared is not None and shared != result:
            raise ValueError('command evidence comparisons require matched environments and clocks')
        shared = result
        edit, scores = result['switch'], outcome['scores']
        repairs = [trial['finish'] - edit for trial in outcome['trials'] if
                   trial['approval'] and trial['route'] == markers.live.TAG and trial['start'] >= edit]
        alarms = [(time - edit, cause) for time, cause in outcome['alarms'] if time >= edit]
        first, cause = min(alarms, default=(None, None))
        frame, marker_stats, counts = telemetry
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **counts, **frame, **marker_stats,
                         first_alarm=first, alarm_cause=cause, repair=min(repairs, default=None),
                         pre_alarm=any(time < edit for time, _ in outcome['alarms']),
                         early=scores['early']['gain'], final=scores['final']['gain'],
                         cumulative=outcome['cumulative_gain'], active=scores['final']['active'],
                         raw=outcome['any_raw_loss'], paid=outcome['paid_loss'], scope=outcome['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(monitor.FAMILIES, range(args.first_draw, args.first_draw + args.draws))
             for law in monitor.PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
