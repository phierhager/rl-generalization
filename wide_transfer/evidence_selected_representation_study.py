"""Prospectively measure charged selection between two frozen representations."""

from itertools import product
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import evidence_selected_representation as selection
from wide_transfer import interventional_motion_external_panel as tasks
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer.panel import REGIMES
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.verify import ROOT


NAMESPACE = 'disclosed-protected-representation-selection'
DRAWS, ENGINEERING = tuple(range(1957000, 1957512)), 1956999
FAMILIES, NOMINATIONS = tasks.FAMILIES, tasks.NOMINATIONS
SHARDS = {family: 48 if spec.qualified else 4 for family, spec in FAMILIES.items()}
MEMORY_FAMILY = tasks.MEMORY_FAMILY
ARMS, PHASES = selection.ARMS, selection.PHASES
regimes = tasks.regimes
LOCK = ROOT/'wide_transfer/evidence-selected-representation-lock.json'
SOURCES = ('WIDE_TRANSFER_EVIDENCE_SELECTED_REPRESENTATION.md', '.github/workflows/wide-transfer-evidence-selected-representation.yml',
           'wide_transfer/evidence_selected_representation.py', 'wide_transfer/evidence_selected_representation_study.py',
           'wide_transfer/interventional_motion_external_recovery.py',
           'wide_transfer/interventional-motion-external-panel-verdict.json',
           'wide_transfer/interventional-motion-readout-development.jsonl')
PANEL = selection.Evaluation(NAMESPACE, FAMILIES, regimes, tasks.Episodes, tasks.reference, tasks.witness,
                             tasks.floor, tasks.raw_return, tasks.ceiling, nominations=NOMINATIONS)


def manifest():
    return dict(predecessor=tasks.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the charged representation comparison changed after registration')
    return file_hash(LOCK)


def matrix(design):
    design.lock()
    return dict(include=[dict(family=family, shard=shard) for family, count in SHARDS.items() for shard in range(count)])


def evaluate(identity, registration):
    if registration != 'wide_transfer.evidence_selected_representation_study':
        raise ValueError('each case must use the same registered protected panel')
    row = PANEL.case(*identity)
    selection.validate(PANEL, row, identity)
    return row


def verdict(cells, _):
    main = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
            if cell['qualified'] and cell['arm'] == selection.PRIMARY}
    expected = {(family, law, phase) for family in NOMINATIONS for law in regimes(family) for phase in PHASES}
    if set(main) != expected:
        raise ValueError('selection requires every registered phase and law')
    late = [main[key] for key in product(NOMINATIONS, REGIMES, PHASES[:2])]
    early = [main[family, law, PHASES[-1]] for family, law in NOMINATIONS.items()]
    adverse = [cell for (_, law, phase), cell in main.items() if law not in REGIMES and phase in PHASES[:2]]
    controls = [cell for cell in cells if not cell['qualified']]
    routed, lift = {}, {}
    for family, good, alternative in ((tasks.TRACK, selection.MOTION, selection.READOUT),
                                      (tasks.CONTRACTS, selection.READOUT, selection.MOTION)):
        for law in ('stationary', NOMINATIONS[family]):
            cell = main[family, law, PHASES[0]]
            routed[f'{family}/{law}'] = lower_event(cell[f'selected_{good}'], cell['draws'], .005/4) >= .95
        lift[family] = all(main[family, 'stationary', phase][f'over_{alternative}_lower'] >= .10
                           and main[family, 'stationary', phase]['risk_pass'] for phase in PHASES[:2])
    early_joint = [(cell['family'], cell['regime']) for cell in early if cell['risk_pass'] and cell['oracle_80']]
    gates = dict(appropriate_selection=all(routed.values()), complementary_lift=all(lift.values()),
                 unconditional_safety=all(cell['unconditional_pass'] for cell in (*late, *adverse, *early)),
                 stationary_alarms=all(cell['false_alarm_upper'] <= .05 for cell in late if cell['regime'] == 'stationary'),
                 refusal=all(cell['control_pass'] for cell in controls),
                 late_gain_and_harm=all(cell['oracle_80'] and cell['risk_pass'] for cell in late),
                 early_gain_and_harm=len(early_joint) >= 2)
    return dict(gates=gates, selection_cases=routed, complementary_lift=lift, early_joint_80=early_joint,
                late_joint_80=sum(cell['oracle_80'] and cell['risk_pass'] for cell in late),
                late_joint_90=sum(cell['oracle_90'] and cell['risk_pass'] for cell in late), passed=all(gates.values()))


def assemble(design, source, output):
    with patch.multiple(reports, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=verdict):
        reports.assemble(design, source, output)


if __name__ == '__main__':
    with patch.multiple(runner, matrix=matrix, evaluate=evaluate, assemble=assemble):
        runner.main()
