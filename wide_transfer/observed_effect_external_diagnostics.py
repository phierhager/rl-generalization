"""Attribute observed-effect transfer losses using the original signed draws."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import observed_effect_external_panel as design
from wide_transfer import observed_effect_external_study as study
from wide_transfer.numeric_feedback_candidate import TAG
from wide_transfer.readout_recovery_attribution import authenticated_rows
from wide_transfer.recurrent_screen_diagnostics import contributions


def stages(row):
    clock = row['switch']
    output = {}
    for arm, ledger in row['arms'].items():
        evidence = ledger['receipt']
        attempts = evidence['attempts']
        alarms = sorted(entry['time'] for entry in ledger['alarms'] if entry['time'] >= clock)
        launches = [item['finish'] for item in attempts if item['approved']]
        restored = [item['finish'] for item in attempts if item['approved'] and item['start'] >= clock]
        numerical = [item for item in attempts if 'numeric_status' in item['fitted']]
        output[arm] = dict(selected=evidence['selected'], attempts=len(attempts), numeric_attempts=len(numerical),
            approved_numeric=sum(item['approved'] and item['rules'][0][0][0] == TAG for item in numerical),
            approved_draw=bool(launches), first_launch=launches[0] if launches else None,
            alarm_delay=alarms[0]-clock if alarms else None,
            restoration_delay=restored[0]-clock if restored else None,
            all_fitting=sum(item['audit']['start']-item['start'] for item in attempts),
            all_entry=sum(item['finish']-item['audit']['start'] for item in attempts),
            statuses=Counter(item['audit']['status'] for item in attempts))
    return output


def stage_summary(groups):
    summary = []
    for (family, law, arm), rows in sorted(groups.items()):
        selected = Counter(item['selected'] for item in rows)
        launches = [item['first_launch'] for item in rows if item['first_launch'] is not None]
        alarms = [item['alarm_delay'] for item in rows if item['alarm_delay'] is not None]
        restored = [item['restoration_delay'] for item in rows if item['restoration_delay'] is not None]
        statuses = Counter()
        for item in rows:
            statuses.update(item['statuses'])
        summary.append(dict(family=family, law=law, arm=arm, draws=len(rows), selected_motion=selected['motion'],
            selected_readout=selected['readout'], invalid_scope=selected[None], released_draws=len(launches),
            post_edit_approved_draws=len(restored), alarmed_draws=len(alarms),
            first_release_median=median(launches) if launches else None,
            alarm_delay_median=median(alarms) if alarms else None,
            post_edit_approval_delay_median=median(restored) if restored else None,
            average_fitting_charge=mean(item['all_fitting'] for item in rows),
            average_entry_charge=mean(item['all_entry'] for item in rows),
            numeric_attempts=sum(item['numeric_attempts'] for item in rows),
            numeric_approvals=sum(item['approved_numeric'] for item in rows),
            approved=statuses['approved'], proposal_missing=statuses['proposal_missing'], gain_unresolved=statuses['gain_unresolved'],
            ordinary_loss=statuses['ordinary_loss'], probe_loss=statuses['probe_loss'], mode_mismatch=statuses['mode_mismatch']))
    return summary


def gain_parts(row, ledger, phase, clock):
    parts = contributions(ledger, clock, phase, row['baseline']['value'], row['ceiling'])
    score = ledger['scores'][phase]
    return dict(parts, effective_operational_share=score['operation'],
                numerical_supported=int(score['numerical_supported']), numerical_fit=int(score['numerical_fit']),
                numerical_active=int(score['numerical_active']), fresh_numerical=int(score['fresh_numerical']))


def gain_summary(gaps, counts):
    return [dict(family=family, law=law, arm=arm, phase=phase, draws=counts[family, law, arm, phase],
                 **{metric: value/counts[family, law, arm, phase] for metric, value in totals.items()})
            for (family, law, arm, phase), totals in sorted(gaps.items())]


def diagnostics(rows, output, *, registration=design):
    expected = {family: set(product(registration.regimes(family), registration.DRAWS))
                for family, spec in registration.FAMILIES.items() if spec.qualified}
    groups, gaps, counts = defaultdict(list), defaultdict(Counter), Counter()
    for row in rows:
        family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
        expected[family].remove((law, draw))
        traces = stages(row)
        for arm, ledger in row['arms'].items():
            groups[family, law, arm].append(traces[arm])
            for phase, clock in zip(study.PHASES[:2], row['clocks'], strict=True):
                key = family, law, arm, phase
                counts[key] += 1
                gaps[key].update(gain_parts(row, ledger, phase, clock))
    if any(expected.values()):
        raise ValueError('diagnostics require the complete qualifying draw roster')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'gain-gap-attribution.csv', gain_summary(gaps, counts))
    write_csv(output/'stage-diagnostics.csv', stage_summary(groups))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('--archives', '--receipts', '--output'):
        parser.add_argument(option, required=True, type=Path)
    parser.add_argument('--composable-effects', action='store_true')
    arguments = parser.parse_args()
    registration = design
    if arguments.composable_effects:
        from wide_transfer import composable_effect_external_panel as registration
    sources = authenticated_rows(arguments.archives, arguments.receipts, registration=registration)
    diagnostics(sources, arguments.output, registration=registration)
