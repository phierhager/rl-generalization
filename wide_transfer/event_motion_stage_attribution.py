"""Count which event and motion components reached release and renewal."""

import argparse
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_program_stage_attribution as previous
from wide_transfer import event_motion_evaluation as study
from wide_transfer import event_motion_external as design
from wide_transfer import event_motion_service as method


PROGRAMS = dict(events=method.events.TAG, history=method.history.TAG, settled_motion=method.geometry.TAG)
STRUCTURED = {*PROGRAMS.values(), *previous.MODELS.values(), *method.shared.LOCAL}


def stages(rows, arm, phase):
    metrics = previous.stages(rows, arm, phase)
    attempts = [previous.trials(row, arm, phase) for row in rows]
    for stage, tag in PROGRAMS.items():
        metrics[f'{stage}_proposed'] = sum(any(item['structured_candidate'] == tag for item in trial) for trial in attempts)
        metrics[f'{stage}_approved'] = sum(any(item['route'] == tag and item['approval'] for item in trial) for trial in attempts)
        metrics[f'{stage}_reused'] = sum(any(item['route'] == tag and item['approval'] and item['reused'] for item in trial)
                                         for trial in attempts)
    metrics['fallback_approvals'] = sum(any(item['approval'] and item['route'] not in STRUCTURED
                                           for item in trial) for trial in attempts)
    metrics['fit_charge_per_draw'] = mean(sum(item['fit_charge'] for item in trial) for trial in attempts)
    metrics['audit_charge_per_draw'] = mean(sum(item['audit_charge'] for item in trial) for trial in attempts)
    if phase == 'after_edit':
        for key, cause in (('event_alarm', 'checked_renewal_events_changed'), ('circuit_withdrawal', 'command_pair_pressure_loss')):
            metrics[key] = sum(any(time >= row['switch'] and alarm == cause for time, alarm in row['arms'][arm]['alarms'])
                               for row in rows)
        metrics['recertified_by_early'] = sum(any(item['approval'] and item['finish'] <= row['clocks']['early']
                                                 for item in trials) for row, trials in zip(rows, attempts, strict=True))
    return metrics


def report(source):
    with patch.object(previous, 'study', study):
        groups = previous.groups(source, design)
    for (family, law), rows in sorted(groups.items()):
        if design.FAMILIES[family].qualified:
            for arm in study.ARMS:
                for phase in previous.PHASES:
                    yield dict(family=family, law=law, arm=arm, phase=phase, **stages(rows, arm, phase))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report(args.source)))
