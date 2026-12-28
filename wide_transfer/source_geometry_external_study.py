"""Measure which protected representation and repair checks transfer."""

from contextlib import contextmanager
from importlib import import_module
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_transition_credit_study as cli
from wide_transfer import persistent_report_external_study as previous
from wide_transfer import persistent_report_portfolio as baseline
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_response_window_study as window
from wide_transfer import scoped_feedback_portfolio as interface
from wide_transfer import source_activity_rebinding as source
from wide_transfer import source_geometry_portfolio as learner


NAMESPACE = 'external-checked-source-geometry'
DRAWS, ENGINEERING = tuple(range(2030400, 2030912)), 2030999
SHARDS, ARMS = previous.SHARDS, previous.ARMS
STAGES = ('source_activity_checks', 'absent_source_checks', 'producer_screens', 'producer_releases',
          'producer_charge', 'wrapped_checks', 'wrapped_fits', 'wrapped_initial', 'wrapped_recertified',
          'wrapped_archives_reused')


def stages(attempts):
    counts = dict.fromkeys(STAGES, 0)
    for attempt in attempts:
        fit = attempt['fitted']
        activity = fit.get('archived_source_activity')
        if activity is not None:
            counts['source_activity_checks'] += 1
            counts['absent_source_checks'] += source.absent(activity)
        repair = fit.get('coherent_fit', {}).get('producer_repair')
        if repair is not None:
            counts['producer_screens'] += 1
            counts['producer_releases'] += attempt['approved'] and repair['selected'] is not None
            counts['producer_charge'] += repair['charge']
        wrapped = fit.get('wrapped_model')
        if wrapped is not None:
            counts['wrapped_checks'] += 1
            counts['wrapped_fits'] += wrapped['circular'] == 'validated'
        if attempt['approved'] and attempt['rules'][0][0][1] == learner.MODE:
            kind = 'initial' if attempt['kind'] == 'initial' else 'recertified'
            counts[f'wrapped_{kind}'] += 1
            repaired = fit.get('transition_repair')
            counts['wrapped_archives_reused'] += repaired is not None and repaired['chosen'] is not None
    return counts


def compare(panel, identity):
    histories = []
    evaluate_case = window.Evaluation.case

    def capture(evaluator, *args):
        full = evaluate_case(evaluator, *args)
        histories.append(full)
        return full

    with (patch.multiple(previous, baseline=baseline, learner=learner),
          patch.object(window.Evaluation, 'case', capture)):
        result = previous.compare(panel, identity)
    if panel.families[identity[0]].qualified:
        for arm, full in zip(ARMS, histories, strict=True):
            attempts = full['arms'][interface.PRIMARY]['receipt']['attempts']
            result['arms'][arm].update(stages(attempts))
    return result


def evaluate(identity, registration):
    return compare(import_module(registration).PANEL, identity)


def matrix(design, shards=SHARDS):
    with patch.object(previous, 'NAMESPACE', NAMESPACE):
        return previous.matrix(design, shards)


@contextmanager
def registration(design):
    with patch.multiple(previous, NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, evaluate=evaluate):
        with previous.registration(design):
            old_cell = harness.cell

            def cell(rows, arm):
                summary = old_cell(rows, arm)
                if design.FAMILIES[summary['family']].qualified:
                    for stage in STAGES:
                        values = [row['arms'][arm][stage] for row in rows]
                        if stage == 'producer_charge':
                            summary['mean_producer_charge'] = mean(values)
                        else:
                            summary[f'{stage}_draws'] = sum(value > 0 for value in values)
                return summary

            with patch.object(harness, 'cell', cell):
                yield


if __name__ == '__main__':
    with patch.multiple(cli, registration=registration, matrix=matrix):
        cli.main()
