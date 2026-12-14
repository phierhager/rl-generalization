"""Count which checked representations and safety stages transfer across a whole panel."""

import argparse
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_program_stage_attribution as previous
from wide_transfer import decision_program_evaluation as study
from wide_transfer import decision_program_portfolio as models
from wide_transfer import shared_program_external as design


TAGS = dict(terminal_context=models.context.TAG, take_away=models.takeaway.TAG, local_feedback=models.feedback.TAG)


def summary(rows, arm, phase):
    measures = previous.stages(rows, arm, phase)
    records = [previous.trials(row, arm, phase) for row in rows]
    for name, tag in TAGS.items():
        measures[f'{name}_proposed'] = sum(any(item['structured_candidate'] == tag for item in trials) for trials in records)
        measures[f'{name}_approved'] = sum(any(item['route'] == tag and item['approval'] for item in trials) for trials in records)
        measures[f'{name}_reused'] = sum(any(item['route'] == tag and item['approval'] and item['reused'] for item in trials)
                                        for trials in records)
    measures['fallback_approvals'] = sum(any(item['approval'] and item['route'] not in (*TAGS.values(), *previous.MODELS.values())
                                             for item in trials) for trials in records)
    measures['fit_charge_per_draw'] = mean(sum(item['fit_charge'] for item in trials) for trials in records)
    measures['audit_charge_per_draw'] = mean(sum(item['audit_charge'] for item in trials) for trials in records)
    if phase == 'after_edit':
        measures['recertified_by_early'] = sum(any(item['approval'] and item['finish'] <= row['clocks']['early']
                                                   for item in trials)
                                               for row, trials in zip(rows, records, strict=True))
        measures['circuit_withdrawal'] = sum(any(time >= row['switch'] and cause == 'command_pair_pressure_loss'
                                                 for time, cause in row['arms'][arm]['alarms']) for row in rows)
        measures['compiled_clock_alarm'] = sum(any(time >= row['switch'] and cause == 'checked_compiled_clock_changed'
                                                   for time, cause in row['arms'][arm]['alarms']) for row in rows)
    return measures


def report(source):
    with patch.object(previous, 'study', study):
        groups = previous.groups(source, design)
    for (family, law), rows in sorted(groups.items()):
        if design.FAMILIES[family].qualified:
            for arm in study.ARMS:
                for phase in previous.PHASES:
                    yield dict(family=family, law=law, arm=arm, phase=phase, **summary(rows, arm, phase))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report(args.source)))
