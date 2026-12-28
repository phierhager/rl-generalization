"""Compare live producer-and-response rebinding on fresh disclosed draws."""

from contextlib import contextmanager
from importlib import import_module
from itertools import product
from statistics import mean
from unittest.mock import patch

from wide_transfer import exclusive_preview_external_panel as earlier
from wide_transfer import live_transition_credit_study as cli
from wide_transfer import persistent_report_external_panel as latest
from wide_transfer import persistent_report_external_study as previous
from wide_transfer import persistent_report_portfolio as baseline
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_response_window_study as window
from wide_transfer import report_role_rebinding as learner
from wide_transfer import scoped_feedback_portfolio as portfolio
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.monitored_composition_transfer import RECOVERY
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


NAMESPACE = 'disclosed-live-report-role-rebinding'
DRAWS, ENGINEERING = tuple(range(2027400, 2027912)), 2027399
SHARDS, ARMS = previous.SHARDS, previous.ARMS
TELEMETRY, PHASE, DIAGNOSIS, REFUSAL = latest.tasks.TELEMETRY, latest.tasks.PHASE, earlier.tasks.MONITOR, latest.REFUSAL
DESIGNS = {TELEMETRY: latest, PHASE: latest, DIAGNOSIS: earlier, REFUSAL: latest}
FAMILIES = {family: design.FAMILIES[family] for family, design in DESIGNS.items()}
NOMINATIONS = {TELEMETRY: 'actions', PHASE: 'objective', DIAGNOSIS: 'dynamics'}
PRIMARY = 'composed_feedback'
CENSOR = RECOVERY
LOCK = ROOT / 'wide_transfer/report-role-rebinding-lock.json'
SOURCES = (
    'WIDE_TRANSFER_REPORT_ROLE_REBINDING.md', '.github/workflows/wide-transfer-report-role-rebinding.yml',
    'wide_transfer/report_role_rebinding.py', 'wide_transfer/report_role_rebinding_study.py',
    'wide_transfer/persistent-report-external-lock.json', 'wide_transfer/persistent-report-external-panel-verdict.json',
    'wide_transfer/exclusive-preview-external-lock.json', 'wide_transfer/persistent_report_portfolio.py',
)


def regimes(family):
    return DESIGNS[family].regimes(family)


def episodes(family, law, at, seed):
    return DESIGNS[family].Episodes(family, law, at, seed)


def reference(world):
    return DESIGNS[world.family].reference(world)


def witness(world, law):
    return DESIGNS[world.family].witness(world, law)


def floor(family, law):
    return DESIGNS[family].floor(family, law)


def ceiling(family, law):
    return DESIGNS[family].ceiling(family, law)


PANEL = portfolio.Evaluation(NAMESPACE, FAMILIES, regimes, episodes, reference, witness, floor, latest.raw_return,
                             ceiling, nominations=NOMINATIONS)


def manifest():
    latest.lock()
    earlier.lock()
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def lock():
    if harness.read_json(LOCK) != manifest():
        raise ValueError('the registered role rebound comparison changed')
    return harness.file_hash(LOCK)


def matrix(design, shards=SHARDS):
    with patch.object(previous, 'NAMESPACE', NAMESPACE):
        return previous.matrix(design, shards)


def evaluate(identity, registration):
    design = import_module(registration)
    original = window.Evaluation.case
    histories = []

    def capture(evaluator, *identity):
        full = original(evaluator, *identity)
        histories.append(full)
        return full

    with patch.multiple(previous, learner=learner, baseline=baseline), patch.object(window.Evaluation, 'case', capture):
        comparison = previous.compare(design.PANEL, identity)
    if design.FAMILIES[identity[0]].qualified:
        for arm, full in zip(ARMS, histories, strict=True):
            attempts = full['arms'][portfolio.PRIMARY]['receipt']['attempts']
            repairs = [item['fitted']['coherent_fit']['producer_repair'] for item in attempts
                       if 'producer_repair' in item['fitted'].get('coherent_fit', {})]
            accepted = sum('producer_repair' in item['fitted'].get('coherent_fit', {}) and item['approved']
                           and item['fitted']['coherent_fit']['producer_repair']['selected'] is not None
                           for item in attempts)
            comparison['arms'][arm].update(producer_screens=len(repairs), producer_releases=accepted,
                                           producer_charge=sum(item['charge'] for item in repairs))
    return comparison


def verdict(cells):
    primary = {(row['family'], row['law']): row for row in cells if row['arm'] == PRIMARY}
    target = primary[TELEMETRY, 'actions']
    ordinary = tuple(primary[key] for key in product(NOMINATIONS, REGIMES))
    adverse = [row for (family, law), row in primary.items() if family != REFUSAL and law not in REGIMES]
    refusals = [row for row in cells if row['family'] == REFUSAL]
    checks = (*ordinary, *adverse)
    gates = dict(
        target_late_joint_80=target['sampled_joint_80'] and target['final_joint_80'],
        early_lift=target['early_recovery_gain_paired_lower'] >= .05,
        sampled_lift=target['sampled_gain_paired_lower'] >= .05,
        faster_recertification=target['recertification_time_saved_lower'] >= 2048,
        preservation=all(row['sampled_gain_paired_lower'] >= -.05 and row['final_gain_paired_lower'] >= -.05
                         for row in ordinary),
        target_harm=target['final_conditional_upper'] is not None and target['final_conditional_upper'] <= .05,
        ordinary_conditional_harm=all(row['final_conditional_upper'] is None or row['final_conditional_upper'] <= .05
                                      for row in ordinary),
        absolute_harm=all(row['final_unconditional_upper'] <= .05 for row in checks),
        stationary_alarms=all(row['final_false_alarm_upper'] <= .05 for row in ordinary if row['law'] == 'stationary'),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in refusals),
    )
    return dict(gates=gates, passed=all(gates.values()),
                target=dict(early_gain=target['early_recovery_gain'], early_lower=target['early_recovery_gain_paired_lower'],
                            early_harm_upper=target['early_recovery_conditional_upper'], recertified=target['recertified'],
                            mean_recertification_delay=target['mean_recertification_delay'],
                            recertification_time_saved_lower=target['recertification_time_saved_lower'],
                            final_gain=target['final_gain'], final_lower=target['final_gain_paired_lower']))


def delay(record):
    time = record['recertification']
    return CENSOR if time is None else min(CENSOR, time)


@contextmanager
def registration(design):
    with patch.multiple(previous, NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, evaluate=evaluate):
        with previous.registration(design):
            previous_cell = harness.cell

            def cell(rows, arm):
                scored = previous_cell(rows, arm)
                if scored['family'] != REFUSAL:
                    scored['mean_clipped_recertification'] = mean(delay(row['arms'][arm]) for row in rows)
                    scored['recertification_time_saved_lower'] = CENSOR * bounded_lower(
                        [(delay(row['arms']['frozen_feedback']) - delay(row['arms'][arm])) / CENSOR for row in rows]
                    )
                    scored['producer_screen_draws'] = sum(row['arms'][arm]['producer_screens'] > 0 for row in rows)
                    scored['producer_release_draws'] = sum(row['arms'][arm]['producer_releases'] > 0 for row in rows)
                    scored['mean_producer_charge'] = mean(row['arms'][arm]['producer_charge'] for row in rows)
                return scored

            with patch.multiple(harness, cell=cell, verdict=verdict):
                yield


if __name__ == '__main__':
    with patch.multiple(cli, registration=registration, matrix=matrix):
        cli.main()
