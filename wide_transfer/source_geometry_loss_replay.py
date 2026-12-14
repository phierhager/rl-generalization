"""Audit operational raw losses in the signed held-out rotor cohort."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import source_geometry_external_panel as panel
from wide_transfer import source_geometry_external_study as study


def signed_records(source, law):
    for artifact in sorted(source.glob(f'{panel.tasks.ROTORS}-{law}-*.jsonl.gz')):
        with gzip.open(artifact, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                yield row['draw'], row


def reproduce(expected):
    family, law, draw = (expected[name] for name in ('family', 'law', 'draw'))
    evaluator = study.window.Evaluation
    original = evaluator.case
    histories = []

    def capture(instance, *identity):
        full = original(instance, *identity)
        histories.append(full)
        return full

    with patch.object(evaluator, 'case', capture):
        replay = study.compare(panel.PANEL, (family, law, draw))
    if json.loads(json.dumps(replay)) != expected:
        raise ValueError('the diagnostic replay must match its signed qualification record')
    result = histories[-1]['arms'][study.interface.PRIMARY]
    attempts = result['receipt']['attempts']
    initial = attempts[0]
    modes = Counter(mode for mode, _, _, _ in initial['audit']['entry_evidence'])
    first_loss = next(iter(result['live_losses']), None)
    affected = [mode for start, finish, operational, mode, _ in result['receipt']['reset_receipts']
                if first_loss is not None and start <= first_loss <= finish and operational]
    if first_loss is not None and len(affected) != 1:
        raise ValueError('the initial operational loss must identify its authenticated reset')
    edit = histories[-1]['switch']
    requests = [reset for reset in result['receipt']['reset_receipts'] if first_loss is not None
                and edit <= reset[0] < first_loss]
    modes_before_loss = [mode for _, _, operational, mode, _ in requests if not operational]
    return dict(draw=draw, law=law, edit_clock=edit, initial_release_clock=initial['finish'],
                initial_controller=initial['rules'][0][0][1], control_trials=modes['control'],
                response_trials=modes['response'], combined_trials=modes['combined'],
                ordinary_trials=modes['ordinary'], first_operational_raw_loss=first_loss,
                delay_from_edit=first_loss - edit if first_loss is not None else None,
                loss_mode=affected[0] if affected else None, paid_loss=result['paid'],
                post_edit_requests_before_loss=len(requests) if first_loss is not None else None,
                post_edit_pressure_checks=len(modes_before_loss) if first_loss is not None else None,
                post_edit_pressure_modes=' / '.join(modes_before_loss))


def report(source, output):
    selected = [(draw,row) for draw,row in signed_records(source,'aliased')
                if any(score['live_loss'] for score in row['arms']['composed_feedback']['scores'].values())]
    if len(selected) != 2:
        raise ValueError('the complete aliased cohort must reproduce both registered operational raw losses')
    matched = dict(signed_records(source,'dynamics'))
    write_csv(output, [reproduce(row) for draw,aliased in sorted(selected) for row in (aliased, matched[draw])])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.source, args.output)
