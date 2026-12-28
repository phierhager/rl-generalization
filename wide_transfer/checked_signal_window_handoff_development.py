"""Use authenticated operating history to shorten a withdrawn window policy's fit."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_coherent_window_service as service
from wide_transfer import reset_receipt_development as authentication


window, coherent = service.window, service.coherent
windows, signals = window.windows, window.prior.signals
BASE_COLLECT, BASE_RENEWAL = window.collect, coherent.Renewal
NAMESPACE = 'disclosed-operating-evidence-memory-repair'
HISTORY = 4


def passive_example(episodes, find_landmarks=window.signal.landmarks):
    paths = [windows.evidence.path(episode) for episode in episodes]
    if len({len(words) for words, _ in paths}) != 1 or any(type(word) is not int for words, _ in paths for word in words):
        return None
    words, actions = map(np.asarray, zip(*paths, strict=True))
    return (words, actions) if find_landmarks(words) is not None else None


def reference_history(paired, native, checked, reference, policy, mode, order, score, floor):
    sample, checked_return = [], authentication.checked_return

    def keep(source, controller, retreat, measure, is_candidate):
        episode, raw = checked_return(source, controller, retreat, measure, is_candidate)
        if not is_candidate:
            sample.append(episode)
        return episode, raw

    with patch.object(authentication, 'checked_return', keep):
        result = paired(native, checked, reference, policy, mode, order, score, floor)
    _, raw, baseline, _, receipts = result
    valid = len(sample) == 1 and len(receipts) == 2 and all(good for _, good in receipts) and baseline == floor
    return result, (sample[0], raw) if valid else None


class Renewal(BASE_RENEWAL):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.readout_policy = None
        self.readout_recent = deque(maxlen=HISTORY)

    def pair_wrapper(self, pair):
        inherited = super().pair_wrapper(pair)

        def observe(native, checked, reference, policy, mode, order, score, floor):
            actor = getattr(policy, 'base', None)
            if policy is not self.readout_policy:
                self.readout_policy = policy
                self.readout_recent.clear()
            if mode != self.capability.catalogue.ordinary or not isinstance(actor, windows.WindowSignal):
                return inherited(native, checked, reference, policy, mode, order, score, floor)
            result, evidence = reference_history(inherited, native, checked, reference, policy, mode, order, score, floor)
            if evidence is not None:
                self.readout_recent.append(evidence)
            return result

        return observe

    def watch_type(self, watch):
        inherited, tracker = super().watch_type(watch), self

        class Watch(inherited):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause and tracker.readout_recent:
                    actor = getattr(tracker.readout_policy, 'base', None)
                    frame = actor.request, actor.idle, actor.command, actor.labels, actor.window
                    tracker.world.readout_monitor_handoff = tracker.world.spent, frame, tuple(tracker.readout_recent), cause
                return cause

        return Watch


def collect(trials, reference, cap, seed, archive, *, use_signal, shape, structural):
    hint = getattr(trials.world, 'readout_monitor_handoff', None)
    trials.world.readout_monitor_handoff = None
    if not hint or not archive or archive[0][0][0][0] != window.TAG:
        return BASE_COLLECT(trials, reference, cap, seed, archive, use_signal=use_signal)
    rules, gain = archive
    (_, length, (old, table)), _ = rules[0]
    stamp, frame, recent, alarm = hint
    coherent_return_drop = len(recent) == HISTORY and max(raw for _, raw in recent) - trials.floor < .8 * gain
    structural_alarm = structural and alarm == 'asynchronous_signal_changed' and len(recent) >= 2
    if stamp != trials.start or frame != (*old[:4], length) or not (coherent_return_drop or structural_alarm):
        return BASE_COLLECT(trials, reference, cap, seed, archive, use_signal=use_signal)
    if not coherent_return_drop:
        recent = recent[-2:]
    passive = passive_example([episode for episode, _ in recent])
    shape['reassigned'] += 1
    gather = windows.evidence.gather

    def bind(source, actor, count, stage):
        if source is trials and stage == 'window_recheck_landmarks' and passive is not None:
            shape['reused_landmarks'] += 1
            return passive
        return gather(source, actor, count, stage)

    with patch.object(windows.evidence, 'gather', bind):
        checked = window.recheck_frame(trials, reference, cap, old[2])
    proposed = window.rebind(trials, reference, checked, length, table, gain) if checked else ()
    if proposed or not trials.clean:
        return proposed, 'decision_rebound' if proposed else 'unverified_window_archive'
    return BASE_COLLECT(trials, reference, cap, seed, None, use_signal=use_signal)


def evaluate(design, identity, *, transfer, structural):
    shape = dict(reassigned=0, reused_landmarks=0)
    with (patch.object(window, 'collect', partial(collect, shape=shape, structural=structural) if transfer else BASE_COLLECT),
          patch.object(coherent, 'Renewal', Renewal if transfer else BASE_RENEWAL)):
        result = service.evaluate(design, identity, NAMESPACE, signal_fit=service.timing.train)
    return result, shape


def compare(identity, *, structural):
    family, _, _ = identity
    design = windows.design if family == window.signal.FAMILY else windows.external
    rows = []
    for arm, transfer in (('fresh_recheck', False), ('operating_evidence', True)):
        case, evidence = evaluate(design, identity, transfer=transfer, structural=structural)
        rows.append(dict(window.previous.summarize(identity, arm, case), **evidence))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--structural', action='store_true')
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    cases = product(windows.FAMILIES, windows.design.regimes(window.signal.FAMILY),
                    range(args.first_draw, args.first_draw + args.draws))
    run = partial(compare, structural=args.structural)
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(run, cases) for row in group])
