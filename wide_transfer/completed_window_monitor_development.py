"""Test structural withdrawal when a complete monitored reply frame disappears."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import censored_portfolio_development as portfolio
from wide_transfer import checked_pressure_memory_service as runtime
from wide_transfer import commitment_slot_transfer_external as older
from wide_transfer import completed_window_transfer_external as disclosed
from wide_transfer import evidence_selected_control as evidence


REFERENCE, PRIMARY = ARMS = 'existing_return_watch', 'checked_missing_reply_frame'
NAMESPACE = 'disclosed-completed-window-structural-withdrawal'
PANELS = {**dict.fromkeys(disclosed.NOMINATIONS, disclosed), **dict.fromkeys(older.NOMINATIONS, older)}
FAMILIES = (disclosed.tasks.INSPECTION, disclosed.tasks.TRIMMING, older.tasks.CENSORED)
BASE_RENEWAL = runtime.PressureMemoryRenewal
ALARM = 'complete_reply_frame_disappeared'


def supported_frame(controller, trial):
    words, _ = evidence.words_and_commands(trial)
    marks = [word for word in words if word in (controller.anchor, controller.request)]
    return any(left == controller.anchor and right == controller.request for left, right in zip(marks, marks[1:]))


def monitored_renewal(counters):
    class Renewal(BASE_RENEWAL):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.unmatched_frame = False

        def pair_wrapper(self, pair):
            parent = super().pair_wrapper(pair)

            def checked_pair(native, checked, baseline, candidate, mode, order, score, floor):
                result = parent(native, checked, baseline, candidate, mode, order, score, floor)
                trial, _, reference, _, receipts = result
                self.unmatched_frame = False
                controller = getattr(candidate, 'base', None)
                if (isinstance(controller, portfolio.timing.reader.Reader) and trial is not None and reference is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)
                        and len(trial.trace) >= checked.interface.horizon - 1 and trial.trace[-1][2].done):
                    counters['completed_window_checks'] += 1
                    self.unmatched_frame = not supported_frame(controller, trial)
                    counters['contradictions'] += self.unmatched_frame
                return result

            return checked_pair

        def watch_type(self, watch):
            parent, renewal = super().watch_type(watch), self

            class Watch(parent):
                def alarm(self, candidate, baseline):
                    result = super().alarm(candidate, baseline)
                    if result is None and renewal.unmatched_frame:
                        renewal.unmatched_frame = False
                        counters['frame_alarms'] += 1
                        return ALARM
                    return result

            return Watch

    return Renewal


def compare(identity):
    family, law, draw = identity
    results, shared = [], None
    for arm in ARMS:
        counts = dict(completed_window_checks=0, contradictions=0, frame_alarms=0)
        renewal = monitored_renewal(counts) if arm == PRIMARY else BASE_RENEWAL
        with patch.object(runtime, 'PressureMemoryRenewal', renewal):
            result = portfolio.run(PANELS[family], identity, portfolio.REBIND, NAMESPACE)
        trace, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('maintain the same sampled world and edit clocks across monitors')
        shared = result
        edit = result['switch']
        final = result['clocks']['final']
        alarms = [(moment-edit, signal) for moment, signal in trace['alarms'] if edit <= moment <= final]
        repairs = [attempt for attempt in trace['trials'] if attempt['approval'] and attempt['route'] == portfolio.timing.TAG
                   and edit <= attempt['start'] <= attempt['finish'] <= final]
        first = min(repairs, key=lambda item: item['finish'], default=None)
        scores = trace['scores']
        results.append(dict(family=family, law=law, draw=draw, arm=arm, early=scores['early']['gain'],
                            sampled=scores['sampled']['gain'], final=scores['final']['gain'],
                            cumulative=trace['cumulative_gain'], active=scores['final']['active'],
                            first_alarm=min((time for time, _ in alarms), default=None),
                            pre_alarm=any(moment < edit for moment, _ in trace['alarms']),
                            recertified=len(repairs), repair=first['finish']-edit if first else None,
                            raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'], **counts))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--families', nargs='+', default=FAMILIES)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(args.families, range(args.first_draw, args.first_draw + args.draws))
             for law in PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
