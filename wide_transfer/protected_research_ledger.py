"""Compile both recovery clocks from the completed protected-policy panels."""

import argparse
from collections import Counter
from csv import DictReader
from itertools import product
from math import isclose
from pathlib import Path
from statistics import median

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.panel import REGIMES
from wide_transfer.triggered_audit_transfer import PHASES


PANELS = (
    ('triggered-audit', 'first_disagreement', 'post-withdrawal audit'),
    ('hazard-screen', 'raw_harm_screen', 'post-withdrawal audit'),
    ('observed-decision', 'observed_feedback', 'post-withdrawal audit'),
    ('compose-decisions', 'composed_feedback', 'post-withdrawal audit'),
    ('composition-backoff', 'stress_test_backoff', 'post-withdrawal audit'),
    ('monitored-composition', 'decision_probe', 'monitored available policy'),
    ('localized-repair', 'localized_repair', 'monitored available policy'),
    ('reset-role', 'reset_evidence', 'operational mixture'),
    ('relative-monitor', 'relative_watch', 'monitored available policy'),
    ('bank-repair', 'bank_after_reversal', 'monitored available policy'),
    ('stream-bank', 'streams', 'monitored available policy'),
    ('guarded', 'repeated_check', 'operational mixture'),
    ('repair-validation', 'validated_challenge', 'operational mixture'),
    ('scope-monitor', 'calibrated_withdrawals', 'operational mixture'),
    ('conditional-repair', 'conditional_repair', 'operational mixture'),
    ('relevant-challenge', 'relevant_control', 'operational mixture'),
    ('local-repeat', 'local_recourse', 'operational mixture'),
    ('recourse-substitute', 'fitted_substitute', 'operational mixture'),
    ('repair-admission', 'metered_reserve', 'operational mixture'),
    ('event-timed', 'event_timed_repair', 'operational mixture'),
    ('shared-event', 'shared_event_log', 'operational mixture'),
    ('event-allocation', 'allocated_event_trials', 'operational mixture'),
    ('feedback-composition', 'composed_followup', 'operational mixture'),
    ('feedback-role', 'cue_role_scope', 'operational mixture'),
    ('protected-prefix', 'prefix_audit_common_rate', 'operational mixture'),
    ('allocated-repair', 'adaptive_audit_and_wider_screen', 'operational mixture'),
    ('history-repair', 'observed_history', 'operational mixture'),
    ('context-repair', 'repeat_context', 'operational mixture'),
    ('repeat-assurance', 'probe_menu_assay', 'operational mixture'),
    ('lease-retention', 'metered_lease_retention', 'operational mixture'),
    ('recurrent-option', 'recurrent_options', 'operational mixture'),
    ('recurrent-service', 'risk_capped_service', 'operational mixture'),
    ('recurrent-screen', 'survey_then_check', 'operational mixture'),
    ('recurrent-replication', 'survey_then_check', 'operational mixture'),
    ('recurrent-context-transfer', 'supported_balanced', 'operational mixture'),
    ('recurrent-feedback-transfer', 'reached_feedback', 'operational mixture'),
    ('recurrent-archive-transfer', 'archive_transform', 'operational mixture'),
    ('persistent-event-external', 'portfolio_cumulative', 'operational mixture'),
    ('combined-external', 'combined_evidence', 'operational mixture'),
    ('cyclic-archive-external', 'archive_rotation', 'operational mixture'),
    ('timed-readout-external', 'readout_portfolio', 'operational mixture'),
    ('readout-recovery-external', 'clock_monitored_readout', 'operational mixture'),
    ('repeated-readout-external', 'recurring_cues_accumulated', 'operational mixture'),
    ('readout-boundary', 'recurring_cues_accumulated', 'operational mixture'),
    ('renewal-readout-external', 'directed_renewal', 'operational mixture'),
    ('interventional-motion-external', 'map_warm', 'operational mixture'),
    ('observed-effect-external', 'observed_effects', 'operational mixture'),
    ('composable-effect-external', 'composed_effects', 'operational mixture'),
    ('readout-response-window-external', 'checked_reply_window', 'operational mixture'),
    ('live-readout-commitment-external', 'restricted_commands', 'operational mixture'),
)
TARGETS = (80, 90)
FLAGS = ('risk_pass', 'oracle_80', 'oracle_90', 'oracle_80_shortfall', 'oracle_90_shortfall')
COMPACT_PANELS = (
    ('live-transition-credit-external', 'transition_transport', 'harm_upper'),
    ('scoped-feedback-external', 'scoped_feedback_portfolio', 'conditional_upper'),
    ('composed-feedback-external', 'composed_feedback', 'conditional_upper'),
    ('adaptive-history-external', 'composed_feedback', 'conditional_upper'),
    ('structured-history-external', 'composed_feedback', 'conditional_upper'),
    ('validated-structure-external', 'composed_feedback', 'conditional_upper'),
    ('causal-timing-external', 'composed_feedback', 'conditional_upper'),
    ('exclusive-preview-external', 'composed_feedback', 'conditional_upper'),
    ('persistent-report-external', 'composed_feedback', 'conditional_upper'),
    ('source-geometry-external', 'composed_feedback', 'conditional_upper'),
    ('terminal-structure-external', 'composed_feedback', 'conditional_upper'),
    ('evidence-selected-external', 'evidence_checks_and_refitting', 'conditional_upper', 4, True),
    ('public-cue-transfer-external', 'retained_cue_rebind_challenge', 'conditional_upper', 4, True,
     ('noisy_two_view_tomography',)),
    ('public-cue-spin-external', 'retained_cue_rebind_challenge', 'conditional_upper', 1, True),
    ('public-segment-count-external', 'segment_counts_renewal', 'conditional_upper', 4, True),
    ('public-role-graph-external', 'renewed_graph', 'conditional_upper', 4, True),
    ('targeted-role-external', 'targeted_renewal', 'conditional_upper', 4, True),
    ('rooted-role-external', 'rooted_watch', 'conditional_upper', 4, True),
    ('checked-program-external', 'program_watch', 'conditional_upper', 4, True),
    ('shared-program-external', 'shared_watch', 'conditional_upper', 4, True),
    ('event-motion-external', 'event_watch', 'conditional_upper', 4, True),
    ('observed-dynamics-external', 'observed_watch', 'conditional_upper', 4, True),
    ('structure-transport-external', 'transfer_watch', 'conditional_upper', 4, True),
    ('reply-composition-external', 'composition_watch', 'conditional_upper', 4, True),
    ('escalated-evidence-external', 'escalation_watch', 'conditional_upper', 4, True),
    ('checked-completion-external', 'completion_watch', 'conditional_upper', 4, True),
    ('clock-context-motion-external', 'clock_motion_watch', 'conditional_upper', 4, True),
    ('randomized-motion-transfer-external', 'pulse_witness_live', 'conditional_upper', 4, True),
    ('delayed-joint-reply-external', 'delayed_motion_and_replies', 'conditional_upper', 4, True),
    ('public-history-reuse-external', 'public_history_reuse', 'conditional_upper', 4, True),
    ('variable-history-transfer-external', 'variable_event_and_signal', 'conditional_upper', 4, True,
     ('native_pig_streak_banking',)),
    ('variable-history-native-companion', 'variable_event_and_signal', 'conditional_upper', 1, True),
    ('coherent-event-transfer-external', 'ranked_coherent_feedback', 'conditional_upper', 4, True),
    ('coherent-window-transfer-external', 'timing_coherent_window', 'conditional_upper', 4, True),
    ('pressure-memory-transfer-external', 'checked_pressure_and_memory', 'conditional_upper', 4, True),
    ('return-map-transfer-external', 'return_map', 'conditional_upper', 4, True),
    ('return-probe-structure-external', 'rechecked_reply_structure', 'conditional_upper', 4, True),
    ('evidence-priority-transfer-external', 'evidence_priority', 'conditional_upper', 4, True),
    ('joint-reply-transfer-external', 'joint_pattern_48', 'conditional_upper', 4, True),
    ('commitment-slot-transfer-external', 'complete_replay_48', 'conditional_upper', 4, True),
    ('contextual-portfolio-transfer-external', 'contextual_reply_fallback', 'conditional_upper', 4, True),
    ('completed-window-transfer-external', 'completed_windows_with_rebind', 'conditional_upper', 4, True),
    ('variable-commitment-transfer-external', 'variable_program_quotient_rebind', 'conditional_upper', 4, True,
     ('continuous_bistable_flexure_control',),
     ('native_pathfinding_two_agent_congestion', 'irreversible_component_pool_partition')),
    ('structural-reply-recovery-external', 'checked_reply_repair_and_delayed_feedback', 'conditional_upper', 4, True),
    ('protected-excitation-external', 'protected_delay_excitation', 'conditional_upper', 4, True),
    ('contextual-delay-transfer-external', 'locally_checked_directional_returns', 'conditional_upper', 4, True),
    ('clock-pressure-transfer-external', 'clock_plan_spread_pressure', 'conditional_upper', 4, True),
    ('matched-pressure-transfer-external', 'spread_common_probe_sequence', 'conditional_upper', 4, True),
    ('repeated-history-transfer-external', 'repeated_history_commands', 'conditional_upper', 4, True),
    ('adaptive-evidence-transfer-external', {
        'continuous_masked_inventory_hedge': 'extend_terminal_fit',
        'stochastic_cyclic_work_migration': 'extend_terminal_fit',
        'stochastic_asynchronous_interval_commitment': 'direct_protected_refinement',
        'irreversible_two_view_graph_cut': 'direct_protected_refinement',
    }, 'conditional_upper', 4, True),
    ('pair-credit-transfer-external', 'joint_pair_fit', 'conditional_upper', 4, True),
    ('observation-binding-transfer-external', 'binding_with_relative_gain_screen', 'conditional_upper', 4, True),
    ('observation-refit-transfer-external', 'profile_against_refit', 'conditional_upper', 4, True),
    ('observation-live-credit-transfer-external', 'screened_reward_credit', 'conditional_upper', 4, True),
    ('live-report-group-external', 'report_groups_with_coherent_queries', 'conditional_upper', 4, True),
    ('live-event-order-external', 'live_event_order_adaptive_queries', 'conditional_upper', 4, True),
    ('live-frame-memory-external', 'live_framed_memory_checked_readmission', 'conditional_upper', 4, True),
    ('live-action-memory-external', 'live_transported_action_memory', 'conditional_upper', 4, True),
    ('live-additive-recipe-external', 'live_checked_additive_recipe', 'conditional_upper', 4, True),
    ('live-recipe-excitation-external', 'live_checked_recipe_targeted_bursts', 'conditional_upper', 4, True),
    ('live-ordinary-readout-credit-external', 'live_ordinary_factored_terminal_credit', 'conditional_upper', 4, True),
    ('live-numeric-transition-pressure-external', 'live_numeric_transition_pressure_check', 'conditional_upper', 4, True),
    ('live-unpaired-public-chart-external', 'live_unpaired_public_chart', 'conditional_upper', 4, True),
    ('live-numeric-archive-screen-external', 'live_matched_archive_numeric_chart', 'conditional_upper', 4, True),
    ('live-checked-representation-external', 'portfolio_checked_representation', 'conditional_upper', 4, True),
    ('live-local-scope-transfer-external', 'local_reference_return', 'conditional_upper', 4, True),
    ('live-replicated-scope-transfer-external', 'replicated_local_reference', 'conditional_upper', 4, True),
    ('live-action-history-scope-transfer-external', 'executed_action_history', 'conditional_upper', 4, True,
     ('native_blackjack_clipped_risk_control',)),
    ('live-checked-state-scope-transfer-external', 'checked_state_recurrence', 'conditional_upper', 4, True),
    ('live-inventory-scope-transfer-external', 'inventory_scope_reassigned', 'conditional_upper', 4, True),
    ('live-serial-readout-transfer-external', 'checked_serial_readout_service', 'conditional_upper', 4, True),
    ('live-selective-serial-recovery-external', 'checked_serial_withdrawal', 'conditional_upper', 4, True),
    ('live-inferred-complete-programs-external', 'inferred_checked_archive', 'conditional_upper', 4, True),
)
QUALIFICATION_KEYS = {'recurrent-replication': 'replication_with_adaptation',
                      'readout-recovery-external': 'qualified_recovery',
                      'repeated-readout-external': 'qualified_repeated_readouts',
                      'readout-boundary': 'qualified_readout_boundary',
                      'renewal-readout-external': 'qualified_directed_renewal'}


def assignment_evidence(root, name, arm, eligible):
    if not eligible or 'effective_operational_share' not in eligible[0]:
        return {}, None
    source = root / f'{name}-gain-gap-attribution.csv'
    with source.open(encoding='utf-8', newline='') as stream:
        rows = [row for row in DictReader(stream) if row['arm'] == arm and row['law'] in REGIMES and row['phase'] == 'final']
    result = {(row['family'], row['law']): row for row in rows}
    expected = {(cell['family'], cell['regime']) for cell in eligible if cell['phase'] == 'final'}
    if len(result) != len(rows) or set(result) != expected:
        raise ValueError(f'{name} requires one original final assignment summary for each ordinary condition')
    return result, file_hash(source)


def panel_rows(root, name, arm, comparison):
    cells = root / f'{name}-panel-cells.csv'
    digest = file_hash(cells)
    with cells.open(encoding='utf-8', newline='') as stream:
        eligible = [row for row in DictReader(stream) if row['qualified'] == 'True' and row['arm'] == arm
                    and row['regime'] in REGIMES and row['phase'] in PHASES]
    index = {(row['family'], row['regime'], row['phase']): row for row in eligible}
    families = tuple(sorted({row['family'] for row in eligible}))
    if len(families) != 3 or len(index) != len(eligible) or set(index) != set(product(families, REGIMES, PHASES)):
        raise ValueError(f'{name} must supply every ordinary law at both registered clocks')
    assignment, assignment_digest = assignment_evidence(root, name, arm, eligible)
    rows = []
    for family, law in product(families, REGIMES):
        row = dict(panel=name, family=family, regime=law, primary_arm=arm, comparison=comparison,
                   source=cells.name, source_sha256=digest)
        draw_counts = set()
        for phase in PHASES:
            cell = index[family, law, phase]
            draw_counts.add(int(cell['draws']))
            if any(cell[flag] not in ('True', 'False') for flag in FLAGS):
                raise ValueError(f'{name} did not publish every gain and safety decision')
            row.update({f'{phase}_{flag}': cell[flag] == 'True' for flag in FLAGS})
            if phase == 'final' and comparison == 'operational mixture' and cell.get('fresh_exposed'):
                draws = int(cell['draws'])
                active = int(cell['active']) / draws
                gain = float(cell['offered_gain'])
                feasible = float(cell['witness']) - float(cell['reference'])
                operation = float(cell.get('operation') or OPERATIONAL)
                if not 0. < operation <= 1.:
                    raise ValueError(f'{name} must supply a positive fixed operational assignment')
                full_assignment_gain = gain / operation
                if assignment:
                    evidence = assignment[family, law]
                    ceiling = float(cell['ceiling']) - float(cell['reference'])
                    share = float(cell['effective_operational_share'])
                    if (int(evidence['draws']) != draws or not isclose(active, float(evidence['available']), abs_tol=1e-12)
                            or not isclose(gain, float(evidence['offered_fraction'])*ceiling, abs_tol=1e-12)
                            or not 0. <= share <= OPERATIONAL*active + 1e-12):
                        raise ValueError(f'{name} assignment evidence must reproduce the registered offered gain')
                    full_assignment_gain = float(evidence['active_candidate_gain'])
                    row['assignment_source_sha256'] = assignment_digest
                    row['final_effective_operational_share'] = share
                row['final_active_share'] = active
                row['final_exposed_share'] = int(cell['fresh_exposed']) / draws
                target = .80 * feasible
                upper_gain = gain + operation * (1. - active)
                row['final_80_point_deficit_after_full_inactive_credit'] = target - upper_gain
                if active > 0. and feasible > 0.:
                    row['final_feasible_gain_share'] = gain / feasible
                    row['final_gain_share_if_all_available'] = gain / (active * feasible)
                    row['final_gain_share_if_all_available_and_assigned'] = (
                        full_assignment_gain / (active * feasible) if assignment else gain / (operation * active * feasible))
                    row['final_80_point_deficit_after_full_assignment_and_inactive_credit'] = (
                        target - full_assignment_gain - (1. - active))
        if min(draw_counts) <= 0 or len(draw_counts) != 1:
            raise ValueError(f'{name} changed its evaluation roster between clocks')
        row['draws'] = draw_counts.pop()
        for target in TARGETS:
            row[f'joint_{target}'] = all(row[f'{phase}_risk_pass'] and row[f'{phase}_oracle_{target}'] for phase in PHASES)
        rows.append(row)
    verdict = read_json(root / f'{name}-panel-verdict.json')
    late_verdict = verdict.get('inherited', verdict)
    for target in TARGETS:
        both_clocks = f'joint_{target}'
        if both_clocks in late_verdict:
            count = sum(row[both_clocks] for row in rows)
            expected = late_verdict[both_clocks]
        else:
            count = sum(row[f'{phase}_risk_pass'] and row[f'{phase}_oracle_{target}'] for row in rows for phase in PHASES)
            expected = late_verdict[f'late_joint_{target}']
        if count != expected:
            raise ValueError(f'{name} does not reproduce the registered joint verdict')
    passed = verdict[QUALIFICATION_KEYS.get(name, 'passed')]
    return rows, passed


def compact_panel_rows(root, name, arm, conditional_metric, family_count=3, shared_risk=False,
                       replications=(), invalid_gain=()):
    source = root / f'{name}-cells.csv'
    digest = file_hash(source)
    with source.open(encoding='utf-8', newline='') as stream:
        cells = [cell for cell in DictReader(stream) if cell['law'] in REGIMES
                 and cell['arm'] == (arm.get(cell['family']) if isinstance(arm, dict) else arm)]
    index = {(cell['family'], cell['law']): cell for cell in cells}
    families = {family for family, _ in index}
    if (len(families) != family_count or len(index) != len(cells) or set(index) != set(product(families, REGIMES))
            or isinstance(arm, dict) and families != set(arm)):
        raise ValueError(f'{name} must include all ordinary conditions')
    excluded = set(replications) | set(invalid_gain)
    if not excluded < families or set(replications) & set(invalid_gain):
        raise ValueError(f'{name} must distinguish replications, invalid gain assessments and first assessments')
    rows = []
    for (family, law), cell in sorted(index.items()):
        draws = int(cell['draws'])
        if draws <= 0:
            raise ValueError(f'{name} needs a positive roster for each condition')
        row = dict(panel=name, family=family, regime=law, primary_arm=cell['arm'], comparison='operational mixture',
                   source=source.name, source_sha256=digest, draws=draws)
        for phase in PHASES:
            prefix = '' if shared_risk else f'{phase}_'
            harm, unconditional = (cell[f'{prefix}{metric}']
                                   for metric in (conditional_metric, 'unconditional_upper'))
            risk = bool(harm) and max(float(harm), float(unconditional)) <= .05
            row[f'{phase}_risk_pass'] = risk
            for target in TARGETS:
                gain_column = f'{phase}_lower' if shared_risk else f'{phase}_gain_lower'
                gain = float(cell[gain_column]) >= target / 100
                row[f'{phase}_oracle_{target}'] = gain
                if str(risk and gain) != cell[f'{phase}_joint_{target}']:
                    raise ValueError(f'{name} changed a signed gain and harm decision')
        for target in TARGETS:
            row[f'joint_{target}'] = all(row[f'{phase}_risk_pass'] and row[f'{phase}_oracle_{target}'] for phase in PHASES)
        rows.append(row)
    verdict = read_json(root / f'{name}-panel-verdict.json')
    if any(sum(row[f'joint_{target}'] for row in rows) != verdict[f'late_joint_{target}'] for target in TARGETS):
        raise ValueError(f'{name} did not reproduce the registered joint verdict')
    return [row for row in rows if row['family'] not in excluded], verdict['passed'] and not excluded


def counts(rows):
    out = dict(conditions=len(rows), families=len({row['family'] for row in rows}),
               both_clock_harm=sum(all(row[f'{phase}_risk_pass'] for phase in PHASES) for row in rows))
    for target in TARGETS:
        groups = Counter(row['family'] for row in rows if row[f'joint_{target}'])
        joint = sum(groups.values())
        gain = sum(all(row[f'{phase}_oracle_{target}'] for phase in PHASES) for row in rows)
        measured = [row for row in rows if all(f'{phase}_oracle_{target}_shortfall' in row for phase in PHASES)]
        shortfall = [row for row in measured if any(row[f'{phase}_oracle_{target}_shortfall'] for phase in PHASES)]
        out[f'joint_{target}'] = joint
        out[f'gain_only_{target}'] = gain - joint
        out[f'harm_only_{target}'] = out['both_clock_harm'] - joint
        out[f'feasible_witness_shortfall_{target}'] = len(shortfall)
        if len(measured) != len(rows):
            out[f'feasible_witness_shortfall_unmeasured_{target}'] = len(rows) - len(measured)
        out[f'feasible_witness_shortfall_with_harm_pass_{target}'] = sum(
            all(row[f'{phase}_risk_pass'] for phase in PHASES) for row in shortfall)
        out[f'final_only_joint_{target}'] = sum(
            row['final_risk_pass'] and row[f'final_oracle_{target}'] and not row[f'joint_{target}'] for row in rows)
        out[f'families_any_joint_{target}'] = len(groups)
        out[f'families_all_joint_{target}'] = sum(count == len(REGIMES) for count in groups.values())
    final_shortfalls = [row for row in rows if 'final_active_share' in row and row['final_oracle_80_shortfall']
                        and all(row[f'{phase}_risk_pass'] for phase in PHASES)]
    if final_shortfalls:
        complete = [row for row in final_shortfalls if 'final_gain_share_if_all_available' in row]
        out['safe_operational_final_shortfalls'] = dict(
            conditions=len(final_shortfalls),
            median_active_share=median(row['final_active_share'] for row in final_shortfalls),
            median_exposed_share=median(row['final_exposed_share'] for row in final_shortfalls),
            active_share_at_least_85=sum(row['final_active_share'] >= .85 for row in final_shortfalls),
            point_deficit_after_full_inactive_credit=sum(
                row['final_80_point_deficit_after_full_inactive_credit'] > 0. for row in final_shortfalls),
            active_quality_conditions=len(complete),
            point_deficit_at_full_availability=sum(row['final_gain_share_if_all_available'] < .80 for row in complete),
            point_deficit_at_full_availability_and_assignment=sum(
                row['final_gain_share_if_all_available_and_assigned'] < .80 for row in complete),
            point_deficit_after_full_assignment_and_inactive_credit=sum(
                row['final_80_point_deficit_after_full_assignment_and_inactive_credit'] > 0. for row in complete),
        )
        if complete:
            out['safe_operational_final_shortfalls'].update(
                median_gain_share=median(row['final_feasible_gain_share'] for row in complete),
                median_gain_share_if_all_available=median(row['final_gain_share_if_all_available'] for row in complete),
            )
    return out


def report(root, output):
    rows, qualifications = [], {}
    for name, arm, comparison in PANELS:
        study, passed = panel_rows(root, name, arm, comparison)
        rows.extend(study)
        qualifications[name] = passed
    for panel in COMPACT_PANELS:
        name = panel[0]
        study, passed = compact_panel_rows(root, *panel)
        rows.extend(study)
        qualifications[name] = passed
    if len({(row['family'], row['regime']) for row in rows}) != len(rows):
        raise ValueError('the ledger requires one first assessment per family and law')
    summary = dict(**counts(rows), studies=len(qualifications), overall_qualifications=sum(qualifications.values()),
                   by_law={law: counts([row for row in rows if row['regime'] == law]) for law in REGIMES},
                   by_comparison={comparison: counts([row for row in rows if row['comparison'] == comparison])
                                  for comparison in sorted({row['comparison'] for row in rows})},
                   by_study={name: counts([row for row in rows if row['panel'] == name]) for name in qualifications})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'protected-research-ledger.csv', rows)
    write_json(output / 'protected-research-ledger.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report(Path(__file__).resolve().parent, args.output)
