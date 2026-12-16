"""Test the same monitoring handoff for recurring commitment repair."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_signal_window_handoff_development as handoff
from wide_transfer import recurring_cadence_early_rebind_development as early


service, cadence = early.service, early.cadence
BASE_RENEWAL, BASE_REBIND = service.Renewal, service.rebind
RETURN_ALARMS = ('return', 'relative', 'paired_gain_drop', 'no_recent_gain')


class Renewal(BASE_RENEWAL):
    def __init__(self, *args, capture_boundary=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.cadence_policy = None
        self.cadence_recent = deque(maxlen=handoff.HISTORY)
        self.capture_boundary = capture_boundary

    def remember(self, reason):
        actor = getattr(self.cadence_policy, 'base', None)
        self.world.cadence_monitor_handoff = self.world.spent, actor.pattern, tuple(self.cadence_recent), reason

    def pair_wrapper(self, pair):
        inherited = super().pair_wrapper(pair)

        def monitor(native, checked, reference, policy, mode, order, score, floor):
            if policy is not self.cadence_policy:
                self.cadence_policy = policy
                self.cadence_recent.clear()
            actor = getattr(policy, 'base', None)
            if isinstance(actor, cadence.Cadence) and mode == self.capability.catalogue.ordinary:
                result, evidence = handoff.reference_history(inherited, native, checked, reference, policy, mode,
                                                              order, score, floor)
                if evidence is not None:
                    self.cadence_recent.append(evidence)
                    if self.capture_boundary:
                        self.remember('ordinary_fit_boundary')
                return result
            return inherited(native, checked, reference, policy, mode, order, score, floor)

        return monitor

    def watch_type(self, watch):
        inherited, tracker = super().watch_type(watch), self

        class Watch(inherited):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause and tracker.cadence_recent:
                    tracker.remember(cause)
                return cause

        return Watch


def rebind(trials, reference, cap, seed, archive, *, counts, accept_return_alarm, capture_boundary):
    hint = getattr(trials.world, 'cadence_monitor_handoff', None)
    trials.world.cadence_monitor_handoff = None
    if hint is not None:
        rules, gain = archive
        (_, _, (record, _)), _ = rules[0]
        start, frame, recent, alarm = hint
        return_drop = len(recent) == handoff.HISTORY and max(raw for _, raw in recent) - trials.floor < .8 * gain
        supported_alarm = alarm == 'recurring_readout_changed' or accept_return_alarm and alarm in RETURN_ALARMS
        changed = len(recent) >= 2 and supported_alarm
        if capture_boundary and alarm == 'ordinary_fit_boundary' and len(recent) >= 2:
            changed = max(raw for _, raw in recent[-2:]) - trials.floor < .8 * gain
        if start == trials.start and frame == cadence.Frame(*record) and (return_drop or changed):
            used = recent if return_drop else recent[-2:]
            passive = handoff.passive_example([episode for episode, _ in used], cadence.boundaries)
            counts['handoff'] += 1
            counts['passive_reuse'] += passive is not None
            return BASE_REBIND(trials, reference, cap, seed, archive, omit_old=True, passive=passive)
    return BASE_REBIND(trials, reference, cap, seed, archive)


def compare(identity, *, accept_return_alarm, capture_boundary):
    rows = []
    for arm, use_history in (('fresh_cadence_evidence', False), ('operating_cadence_evidence', True)):
        count = dict(handoff=0, passive_reuse=0)
        tracker = partial(Renewal, capture_boundary=capture_boundary) if use_history else BASE_RENEWAL
        reacquire = partial(rebind, counts=count, accept_return_alarm=accept_return_alarm,
                            capture_boundary=capture_boundary) if use_history else BASE_REBIND
        with (patch.object(cadence, 'choose', early.choose),
              patch.multiple(service, Renewal=tracker, rebind=reacquire)):
            result = service.evaluate(cadence.design, identity, recurring=True)
        rows.append(dict(service.window.previous.summarize(identity, arm, result), **count))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--return-alarm', action='store_true')
    cli.add_argument('--fit-boundary', action='store_true')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product((cadence.FAMILY,), cadence.design.regimes(cadence.FAMILY),
                    range(args.first_draw, args.first_draw + args.draws))
    run = partial(compare, accept_return_alarm=args.return_alarm, capture_boundary=args.fit_boundary)
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(run, cases) for row in group])
