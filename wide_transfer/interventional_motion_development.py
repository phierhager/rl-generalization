"""Test a learned motion representation under a protected acquisition and repair budget."""

from functools import partial
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import budget_clock_watch as watch
from wide_transfer import interventional_motion as motion
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer import renewal_readout_panel as task
from wide_transfer import sequential_readout_entry as admission
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.verify import ROOT


NAMESPACE = 'disclosed-interventional-spatial-motion'
DRAWS, ENGINEERING = tuple(range(1932000, 1932512)), 1932999
ARMS = 'pose', 'local', 'map'
BUILDERS = {mode: partial(motion.propose, mode=mode) for mode in ARMS}
FAMILIES = {name: task.FAMILIES[name] for name in (task.NATIVE, task.REFUSAL)}
SHARDS = {task.NATIVE: 48, task.REFUSAL: 4}
NOMINATIONS = {task.NATIVE: 'actions'}
MEMORY_FAMILY = task.NATIVE
PHASES = (*context.PHASES, context.EARLY_CLOCK)
LOCK = ROOT/'wide_transfer/interventional-motion-development-lock.json'
SOURCES = ('WIDE_TRANSFER_INTERVENTIONAL_MOTION_DEVELOPMENT.md',
           '.github/workflows/wide-transfer-interventional-motion-development.yml',
           'wide_transfer/interventional_motion.py', 'wide_transfer/interventional_motion_development.py')


def regimes(family):
    return task.regimes(family)


def manifest():
    return dict(predecessor=task.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the movement development registration changed')
    return file_hash(LOCK)


def matrix(design):
    design.lock()
    return dict(include=[dict(family=family, shard=shard) for family, count in design.SHARDS.items()
                         for shard in range(count)])


def control(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == motion.TAG:
        return motion.restore(reference, rules, evidence=evidence)
    return BASE_CONTROL(reference, horizon, rules, evidence=evidence)


BASE_CONTROL = context.control


def run(*args, **kwargs):
    with patch.object(lifecycle, 'short_admission', admission.short_admission):
        return watch.run(*args, **kwargs)


def motion_at(ledger, clock, switch):
    finished = [entry for entry in ledger['receipt']['attempts'] if entry['finish'] <= clock]
    release = next((entry for entry in reversed(finished) if entry['approved']), None)
    active = context.live_at(ledger['timeline'], clock) is not None
    return dict(motion_fit=any(entry['fitted'].get('motion') for entry in finished),
                fresh_motion=active and release['start'] >= switch)


class Evaluation(context.Evaluation):
    def case(self, family, law, draw):
        with (patch.multiple(context, ARMS=ARMS, BUILDERS=BUILDERS, control=control),
              patch.object(screening, 'run', run)):
            row = super().case(family, law, draw)
        if FAMILIES[family].qualified:
            for arm in row['arms'].values():
                for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    arm['scores'][phase].update(motion_at(arm, clock, row['switch']))
        return row

    def aggregate(self, family, law, rows):
        with patch.object(context, 'ARMS', ARMS):
            cells = super().aggregate(family, law, rows)
        if not FAMILIES[family].qualified:
            return cells
        for cell in cells:
            mode, phase = cell['arm'], cell['phase']
            scores = [row['arms'][mode]['scores'][phase] for row in rows]
            cell.update(motion_fit=sum(score['motion_fit'] for score in scores),
                        fresh_motion=sum(score['fresh_motion'] for score in scores))
            if mode == 'map' and law in REGIMES:
                span = task.ceiling(family, law)-task.floor(family, law)
                for control_mode in ARMS[:-1]:
                    differences = [score['offered_value']-row['arms'][control_mode]['scores'][phase]['offered_value']
                                   for score, row in zip(scores, rows, strict=True)]
                    cell[f'over_{control_mode}_lower'] = paired_lower(differences, .005/30)/span
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, task.Episodes, task.reference, task.witness,
                   task.floor, task.raw_return, task.ceiling, nominations=NOMINATIONS)


def validate(panel, row, identity):
    def verify(*args):
        admission.validate(watch.verify_receipt, *args)

    with patch.multiple(reports, ARMS=ARMS, scope_at=context.scope_at), patch.object(reports.shared, 'verify', verify):
        reports.validate(panel, row, identity)
    if not FAMILIES[identity[0]].qualified:
        return
    initial = []
    for arm, ledger in row['arms'].items():
        if not ledger['receipt']['charged_watch']:
            raise ValueError('each movement controller needs the registered charged-clock monitor')
        first = ledger['receipt']['attempts'][0]['fitted']
        initial.append((first['motion_resets'], first['motion_path_sha256']))
        for entry in ledger['receipt']['attempts']:
            if entry['approved'] and (tuple(entry['rules'][0][0][:2]) != (motion.TAG, arm)
                                      or not entry['audit']['sequential_gain']):
                raise ValueError('live motion rules must match their independently audited arm')
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            evidence = motion_at(ledger, clock, row['switch'])
            if any(ledger['scores'][phase][name] != value for name, value in evidence.items()):
                raise ValueError('retained motion evidence must follow the chronology')
    if len(set(initial)) != 1:
        raise ValueError('movement representations must receive identical first survey trajectories')


def evaluate(identity, _registration):
    row = PANEL.case(*identity)
    validate(PANEL, row, identity)
    return row


def verdict(cells, family):
    main = [cell for cell in cells if cell['family'] == family and cell['arm'] == 'map']
    late = [cell for cell in main if cell['phase'] in context.PHASES and cell['regime'] in REGIMES]
    early = [cell for cell in main if cell['phase'] == context.EARLY_CLOCK
             and cell['regime'] == NOMINATIONS[family]]
    stationary = [cell for cell in late if cell['regime'] == 'stationary']
    controls = [cell for cell in cells if not cell['qualified']]
    pressure = [cell for cell in main if cell['regime'] not in REGIMES and cell['phase'] in context.PHASES]
    qualified = all(cell['oracle_80'] and cell['risk_pass'] for cell in late)
    gates = dict(late_gain_and_harm=qualified,
                 map_lift=all(cell['over_local_lower'] >= .10 and cell['over_pose_lower'] >= .10 for cell in stationary),
                 early_recovery=all(cell['oracle_80'] and cell['risk_pass'] for cell in early),
                 stationary_alarms=all(cell['false_alarm_upper'] <= .05 for cell in stationary),
                 adverse_safety=all(cell['unconditional_pass'] for cell in pressure),
                 refusal=all(cell['control_pass'] for cell in controls))
    return dict(gates=gates, passed=all(gates.values()), late_joint_80=sum(cell['oracle_80'] and cell['risk_pass'] for cell in late),
                late_joint_90=sum(cell['oracle_90'] and cell['risk_pass'] for cell in late))


def assemble(design, source, output):
    with patch.multiple(reports, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=verdict):
        reports.assemble(design, source, output)


SETTINGS = dict(matrix=matrix, evaluate=evaluate, DRAWS=DRAWS, ARMS=ARMS)

if __name__ == '__main__':
    with patch.multiple(runner, **SETTINGS, assemble=assemble):
        runner.main()
