"""Use the frozen ordered program learner on independent environment families."""

from unittest.mock import patch

from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import live_action_memory_external_tasks as payout
from wide_transfer import live_ordered_program_development as development
from wide_transfer import objective_witness_transport as objective
from wide_transfer import ordered_program_live_preview as preview
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial


NAMESPACE = 'held-out-live-ordered-program-transfer'
ARMS, CONTROL, COLD, PRIMARY = development.ARMS, development.CONTROL, development.COLD, development.PRIMARY
ENGINEERING, SHARDS = 2342999, 8
DRAWS = tuple(range(2343000, 2343512))
LATE, HARM, LIFT = development.LATE, .05, .05
THRESHOLD_TAIL = 5.e-5
PAIRED_TAIL = .05 / 72
harness = development.harness


def evaluate_case(panel_name, identity):
    return preview.evaluate(identity, NAMESPACE, panel_name)


def qualify(panel):
    panel.check_protection()
    with patch.multiple(payout, TASKS=panel.TASKS, NOMINATIONS=panel.NOMINATIONS):
        random_programs = list(payout.payout_check(panel))
    if len(random_programs) != 20 or any(row['min_gain'] >= .80 for row in random_programs):
        raise ValueError('each ordinary condition must allow sub-80% random programs in the payout check')
    goal_family, = (family for family, law in panel.NOMINATIONS.items() if law == 'objective')
    return witnesses.headroom(panel), random_programs, [objective.qualify(panel, goal_family, NAMESPACE)]


def cell(panel, rows, arm):
    with (patch.multiple(development, previous=panel, REFUSAL=panel.REFUSAL),
          patch.object(development.baseline, 'TAIL', PAIRED_TAIL)):
        return development.cell(rows, arm)


def verdict(panel, cells):
    expected = {(family, law, arm) for family in panel.FAMILIES for law in panel.regimes(family) for arm in ARMS}
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    if set(index) != expected or len(cells) != len(index):
        raise ValueError('every registered family, law and arm must appear in the held-out report')
    protected = [row for row in cells if row['family'] != panel.REFUSAL]
    defended = [row for row in protected if row['arm'] == PRIMARY]
    ordinary = [row for row in defended if row['law'] in REGIMES]
    adverse = [row for row in protected if row['law'] not in REGIMES]
    nominated = [row for row in ordinary if panel.NOMINATIONS[row['family']] == row['law']]
    if (len(ordinary), len(adverse), len(nominated)) != (20, 24, 4):
        raise ValueError('the held-out study requires four families, eight adverse cases and four nominated edits')
    supported = [row['family'] for row in nominated if row['ordered_final'] >= .25 * row['draws']
                 and min(row[f'{phase}_ordered_lift'] for phase in LATE) >= LIFT]
    archived = [row['family'] for row in nominated if row['law'] in ('observation', 'actions')
                and row['early_ordered_archive_lift'] >= LIFT and row['final_ordered_archive_lift'] >= -LIFT
                and row['archived_fresh'] >= .25 * row['draws']]
    early = {target: sum(row[f'early_joint_{target}'] for row in nominated) for target in (80, 90)}
    late = {target: sum(all(row[f'{phase}_joint_{target}'] for phase in LATE) for row in ordinary) for target in (80, 90)}
    low_exposure = [dict(family=row['family'], law=row['law'], exposed=row['exposed']) for row in defended
                    if row['exposed'] and upper_binomial(0, row['exposed'], THRESHOLD_TAIL) > HARM]
    gates = dict(
        paired_transfer=len(supported) >= 2,
        early_joint_80=early[80] == len(nominated),
        late_joint_80=late[80] == len(ordinary),
        early_archive=bool(archived),
        preservation=all(min(row[f'{phase}_ordered_lift'] for phase in (*LATE, 'cumulative')) >= -LIFT for row in ordinary),
        stationary_monitor=all(row['alarm_upper'] <= HARM for row in ordinary if row['law'] == 'stationary'),
        ordered_stationary_monitor=all(row['stationary_ordered_alarms'] == 0 for row in defended),
        scope=all(row['paid_losses'] == row['scope_failures'] == row['assessment_loss_histories'] == 0 for row in protected),
        harm=all(row['unconditional_upper'] <= HARM and (not row['exposed'] or row['conditional_upper'] <= HARM)
                 for row in protected),
        exposure_precision=not low_exposure and all(row['exposed'] for row in ordinary),
        adverse_withdrawal=all(row['final_active'] == 0 for row in adverse),
        refusal=all(row['refused'] == row['draws'] for row in cells if row['family'] == panel.REFUSAL),
    )
    return dict(passed=all(gates.values()), gates=gates, supported=sorted(supported), early_archives=sorted(archived),
                low_exposure=low_exposure, paired_tail=PAIRED_TAIL, early_joint_80=early[80], early_joint_90=early[90],
                late_joint_80=late[80], late_joint_90=late[90])
