"""Compare archived and fresh numeric credit in the same live return screen."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_numeric_archive_screen_development as learners
from wide_transfer import live_unpaired_public_chart_runner as earlier


CONTROL, MATCHED, PRIMARY = ARMS = learners.prior.CONTROL, learners.FRESH, learners.ARCHIVE
NAMESPACE = 'held-out-live-numeric-archive-screen'
SHARDS, ENGINEERING = 8, 2310999
DRAWS = tuple(range(2311000, 2312024))
LATE, LIFT = ('sampled', 'final'), earlier.LIFT
grouped, harness = earlier.earlier, earlier.harness


def evaluate_case(module, identity):
    design = import_module(module)
    base = learners.prior.build
    shared, control = base.collect(design, identity, CONTROL, NAMESPACE)
    traces = {CONTROL: control}
    for arm in (MATCHED, PRIMARY):
        header, traces[arm] = learners.collect(design, identity, arm, NAMESPACE)
        if header != shared:
            raise ValueError('all three policies must share shocks, the scope and the assessment clocks')
    return dict(shared, arms=traces)


def cell(panel, rows, arm):
    with patch.multiple(grouped, CONTROL=CONTROL, GROUPED=MATCHED, PRIMARY=PRIMARY, ARMS=ARMS):
        result = grouped.cell(panel, rows, arm)
    if result['family'] == panel.REFUSAL:
        return result
    result.update(archive_screened=0, archive_nominated=0, archive_approved_early=0, archive_approved_sampled=0,
                  archive_approved_final=0, archive_active_final=0)
    for row in rows:
        trace, changed = row['arms'][arm], row['switch']
        eligible = [event for event in trace['binding_events']
                    if event['start'] >= changed and event.get('transport_offered')]
        offered = {event['start'] for event in eligible if event.get('transport_nominated')}
        approved = [trial for trial in trace['trials'] if trial['approval']]
        checked = [trial for trial in approved if trial['start'] in offered and trial['repair_challenges']]
        result['archive_screened'] += bool(eligible)
        result['archive_nominated'] += bool(offered)
        for phase in ('early', *LATE):
            result[f'archive_approved_{phase}'] += any(trial['finish'] <= row['clocks'][phase] for trial in checked)
        final = [trial for trial in approved if trial['finish'] <= row['clocks']['final']]
        result['archive_active_final'] += bool(final and trace['scores']['final']['active']
                                               and max(final, key=lambda trial: trial['finish']) in checked)
    return result


def verdict(panel, cells):
    inherited = [dict(row, group_approved_by_final=row.get('archive_approved_final', 0)) for row in cells]
    with patch.multiple(grouped, CONTROL=CONTROL, GROUPED=MATCHED, PRIMARY=PRIMARY, ARMS=ARMS):
        result = grouped.verdict(panel, inherited)
    paired = sorted(row['family'] for row in cells
                    if row['arm'] == PRIMARY and panel.NOMINATIONS.get(row['family']) == row['law']
                    and min(row[f'{phase}_lift_vs_grouped'] for phase in LATE) >= LIFT
                    and row['archive_approved_final'] >= .10 * row['draws'])
    result['reuse_at_equal_screen_slots'] = paired
    result['gates']['matched_screen_transfer'] = len(paired) >= 2
    result['passed'] = all(result['gates'].values())
    return result


def registration(panel):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in panel.FAMILIES},
                            ARMS=ARMS, matrix=panel.matrix, case=partial(evaluate_case, panel.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=panel.lock, roster=panel.roster,
                          cell=partial(cell, panel), verdict=partial(verdict, panel))
