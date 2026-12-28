"""Compare when the existing gain watch acquires its stationary reference returns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_json
from wide_transfer import cyclic_scope_change_development as disclosed
from wide_transfer import evidence_selected_service as service
from wide_transfer.live_replicated_scope_transfer_external_tasks import PhaseUnwrapping
from wide_transfer.paired_gain_watch import PairedGainWatch


STREAMS, OPERATING = 64, 36


def monitor(values, calibration, stream):
    margin = service.PRACTICAL_MARGIN * (1. - PhaseUnwrapping.baseline) / PhaseUnwrapping.width
    watcher = PairedGainWatch(f'cyclic-return-watch:{stream}', service.CALIBRATION, service.BLOCK,
                              margin, service.STATIONARY_TAIL, service.LOOKS)
    for gain in calibration:
        watcher.observe(gain, 0.)
    for index, gain in enumerate(values):
        if watcher.observe(gain, 0.):
            return index
    return None


def replay(actor, stream):
    change = 7 * stream % 19
    first = 10000 + 100 * stream
    calibration = [disclosed.simulate(actor, 'stationary', first + OPERATING + index)['gain']
                   for index in range(service.CALIBRATION)]
    stationary = [disclosed.simulate(actor, 'stationary', first + index)['gain'] for index in range(OPERATING)]
    objective = stationary[:change]
    for index in range(change, OPERATING):
        switch = None if index == change else 0
        objective.append(disclosed.simulate(actor, 'objective', first + index, switch=switch)['gain'])
    return dict(stream=stream, edit_episode=change, stationary_mean=mean(stationary),
                objective_mean=mean(objective[change:]), stationary_live_calibration=monitor(stationary, (), stream),
                stationary_prior_calibration=monitor(stationary, calibration, stream),
                changed_live_calibration=monitor(objective, (), stream),
                changed_prior_calibration=monitor(objective, calibration, stream))


def summarize(rows):
    totals = {}
    for arm in ('live_calibration', 'prior_calibration'):
        alarms = [(row[f'changed_{arm}'], row['edit_episode']) for row in rows]
        detected = [alarm - change + 1 for alarm, change in alarms if alarm is not None and alarm >= change]
        totals[arm] = dict(detections=len(detected),
                           pre_edit_alarms=sum(alarm is not None and alarm < change for alarm, change in alarms),
                           stationary_alarms=sum(row[f'stationary_{arm}'] is not None for row in rows),
                           median_returns_to_alarm=median(detected) if detected else None,
                           max_returns_to_alarm=max(detected) if detected else None)
    return dict(streams=len(rows), operating_resets=OPERATING, calibration_resets=service.CALIBRATION,
                mean_stationary=mean(row['stationary_mean'] for row in rows),
                mean_changed=mean(row['objective_mean'] for row in rows), watches=totals, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    actor, _ = disclosed.fit('stationary')
    if actor is None:
        raise ValueError('the disclosed gain comparison requires the stationary policy')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_json(args.output, summarize(list(pool.map(partial(replay, actor), range(STREAMS)))))
