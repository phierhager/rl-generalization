"""Replay bounded-gain monitors up to the original operating policy's withdrawal."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from math import log
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verification
from wide_transfer.deadline_identification_frontier import binary_kl
from wide_transfer.live_frame_memory_development import live
from wide_transfer.offline_restart_probe_monitor import RestartingEvidence, bounded_decline_log_factor


PANELS = 'live_frame_memory_external', 'live_action_memory_external'
SPACING = live.boundary.spacing
CALIBRATION = 32


def roster(design, verified):
    seen = Counter()
    for row in verification.verified_rows(design, verified):
        family, law, draw = (row[label] for label in ('family', 'law', 'draw'))
        initial = row['arms'][design.study.PRIMARY]['initial']
        if law not in ('stationary', design.NOMINATIONS[family]) or initial is None:
            continue
        shard = (draw - design.DRAWS[0]) % design.SHARDS
        key = family, law, shard
        if not seen[key]:
            seen[key] += 1
            yield design.__name__, row


def calibration_floor(values, alpha):
    upper, lower = mean(values), 0.0
    empirical, budget = upper, -log(alpha) / len(values)
    for _ in range(45):
        middle = (lower + upper) / 2.0
        if binary_kl(empirical, middle) > budget:
            lower = middle
        else:
            upper = middle
    return lower


def alarms(records, floor, alpha):
    monitor = RestartingEvidence(alpha)
    for _, finish, value in records:
        monitor.observe(bounded_decline_log_factor(value, floor))
        if monitor.alarm is not None:
            return finish
    return None


def assess(item):
    module, signed = item
    design = import_module(module)
    family, law, draw = (signed[label] for label in ('family', 'law', 'draw'))
    arm = design.study.PRIMARY
    trace = signed['arms'][arm]
    initial = trace['initial']
    halt = min((clock for clock, _ in trace['alarms'] if clock >= initial), default=trace['spent'])
    scale = design.ceiling(family, law) - design.FAMILIES[family].baseline
    records = []
    original = SPACING.monitor

    def capture(batch):
        parent = original(batch)

        def factory(frame, roles):
            class Renewal(parent(frame, roles)):
                def pair_wrapper(self, pair):
                    inherited = super().pair_wrapper(pair)

                    def save(native, checked, reference, policy, mode, order, score, floor):
                        start = checked.spent
                        result = inherited(native, checked, reference, policy, mode, order, score, floor)
                        _, value, baseline, done, receipts = result
                        ordinary = mode == self.capability.catalogue.ordinary
                        complete = baseline is not None and done is not None and len(receipts) == 2
                        if (initial <= start <= checked.spent <= halt and ordinary and complete
                                and all(good for _, good in receipts)):
                            gain = (value - baseline) / scale
                            if not -1.0 <= gain <= 1.0 + 1e-12:
                                raise ValueError('the protected difference must fit the replay score scale')
                            records.append((start, checked.spent, (min(gain, 1.0) + 1.0) / 2.0))
                        return result

                    return save

            return Renewal

        return factory

    with patch.object(SPACING, 'monitor', capture):
        header, replay = design.study.learner.collect(design, (family, law, draw), arm, design.study.NAMESPACE)
    if (json.loads(json.dumps(header)) != {key: value for key, value in signed.items() if key != 'arms'}
            or json.loads(json.dumps(replay)) != trace):
        raise ValueError('instrumented replay must reproduce the authenticated original history')
    before = [2.0 * value - 1.0 for _, end, value in records if end < signed['switch']]
    after = [2.0 * value - 1.0 for start, _, value in records if start >= signed['switch']]
    floor = calibration_floor([value for _, _, value in records[:CALIBRATION]], 0.025) if len(records) >= CALIBRATION else None
    calibrated = alarms(records[CALIBRATION:], floor, 0.025) if floor is not None else None
    payload = (json.dumps(signed, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(family=family, law=law, draw=draw, switch=signed['switch'], incumbent_start=initial,
                original_halt=halt, original_alarm=any(clock == halt for clock, _ in trace['alarms']),
                fixed_alarm=alarms(records, 0.75, 0.05), calibrated_alarm=calibrated,
                calibrated_lower=2.0 * floor - 1.0 if floor is not None else None,
                pre_count=len(before), post_count=len(after),
                pre_mean=mean(before) if before else None, post_mean=mean(after) if after else None,
                source_sha256=sha256(payload).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--design', choices=PANELS, required=True)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    options = cli.parse_args()
    chosen = import_module(f'wide_transfer.{options.design}')
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, list(pool.map(assess, roster(chosen, options.verified_report))))
