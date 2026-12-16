"""Compare cold and warm recertification of learned spatial controllers."""

from dataclasses import replace
from functools import partial, reduce
from math import gcd
from unittest.mock import patch

from wide_transfer import interventional_motion as motion
from wide_transfer import interventional_motion_development as development
from wide_transfer import interventional_motion_monitor as monitor
from wide_transfer import interventional_motion_source_recovery as recovery
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower


ARMS = 'pose', 'map_cold', 'map_warm'
PRIMARY = ARMS[-1]
MODES = dict(pose='pose', map_cold='map', map_warm='map')
BUILDERS = {name: partial(motion.propose, mode=mode) for name, mode in MODES.items()}
PHASES = development.PHASES
FIELDS = motion.fit_fields
LIFT_TAIL = .005/45


def lattice(rows):
    values = {value for before, _, after in rows for value in (before, after)}
    if len(values) < 4:
        return 0, 0
    origin = min(values)
    unit = reduce(gcd, (value-origin for value in values))
    return unit, origin % unit


def normalized_fields(fit, check, geometry):
    step, origin = lattice(fit)
    if step <= 1 or geometry.unit % step or lattice(check) != (step, origin):
        return FIELDS(fit, check, geometry)

    def normalize(rows):
        return tuple(((before-origin)//step, action, (after-origin)//step) for before, action, after in rows)

    fields = FIELDS(normalize(fit), normalize(check), replace(geometry, unit=geometry.unit//step))
    return tuple(replace(field, residue=field.residue*step) if field is not None else None for field in fields)


def run(world, reference, seed, floor, score, arm, **kwargs):
    warm = arm == PRIMARY
    return monitor.run(world, reference, seed, floor, score, arm, structural=warm, reuse=warm, **kwargs)


def warm_at(ledger, clock, active):
    if not active:
        return False
    release = next(entry for entry in reversed(ledger['receipt']['attempts'])
                   if entry['finish'] <= clock and entry['approved'])
    return bool(release['fitted'].get('warm_rebind'))


class Evaluation(development.Evaluation):
    def case(self, family, law, draw):
        with (patch.multiple(development, ARMS=ARMS, BUILDERS=BUILDERS, FAMILIES=self.families, run=run),
              patch.object(motion, 'fit_fields', normalized_fields)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    score = ledger['scores'][phase]
                    score['warm_active'] = warm_at(ledger, clock, score['active'])
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(development, ARMS=ARMS, FAMILIES=self.families):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified or law not in REGIMES:
            return cells
        width = self.ceiling(family, law)-self.enforced_floor(family, law)
        for cell in cells:
            phase = cell['phase']
            for comparison in ARMS[:-1]:
                if cell['arm'] == PRIMARY:
                    pairs = [row['arms'][PRIMARY]['scores'][phase]['offered_value']
                             -row['arms'][comparison]['scores'][phase]['offered_value'] for row in rows]
                    cell[f'over_{comparison}_lower'] = paired_lower(pairs, LIFT_TAIL)/width
            if cell['arm'] == PRIMARY:
                events = [row['arms'][PRIMARY]['scores'][phase] for row in rows]
                cell['warm_active'] = sum(score['warm_active'] for score in events)
        return cells


def verify(receipt, *args):
    return monitor.verify(receipt, *args)


def validate(panel, row, identity):
    with patch.object(reports, 'ARMS', ARMS), patch.object(reports.shared, 'verify', verify):
        reports.validate(panel, row, identity)
    if not panel.families[identity[0]].qualified:
        return
    initials = []
    for arm, ledger in row['arms'].items():
        receipt = ledger['receipt']
        if receipt.get('structural_motion_watch', False) != (arm == PRIMARY):
            raise ValueError('only the registered primary arm may act on checked motion contradictions')
        initial = receipt['attempts'][0]['fitted']
        initials.append((initial['motion_resets'], initial['motion_path_sha256']))
        for attempt in receipt['attempts']:
            if attempt['approved'] and tuple(attempt['rules'][0][0][:2]) != (motion.TAG, MODES[arm]):
                raise ValueError('released motion rules do not match the registered arm')
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            if score['warm_active'] != warm_at(ledger, clock, score['active']):
                raise ValueError('warm repair counts must follow the independent entry receipt')
    if len(set(initials)) != 1:
        raise ValueError('all motion arms must receive the same first fitting evidence')


def verdict(cells, nominations):
    ordinary = [cell for cell in cells if cell['qualified'] and cell['arm'] == PRIMARY and cell['regime'] in REGIMES]
    late = [cell for cell in ordinary if cell['phase'] in PHASES[:2]]
    early_selected = [cell for cell in ordinary if cell['phase'] == PHASES[-1]
                      and cell['family'] in nominations and nominations[cell['family']] == cell['regime']]
    if len(early_selected) != len(nominations):
        raise ValueError('every primary family needs its registered early change comparison')
    early = [(cell['family'], cell['regime']) for cell in early_selected
             if cell['risk_pass'] and cell['oracle_80'] and cell['over_map_cold_lower'] >= .05]
    adverse = [cell for cell in cells if cell['qualified'] and cell['arm'] == PRIMARY
               and cell['regime'] not in REGIMES and cell['phase'] in PHASES[:2]]
    controls = [cell for cell in cells if not cell['qualified']]
    gates = dict(late_gain_and_harm=bool(late) and all(cell['risk_pass'] and cell['oracle_80'] for cell in late),
                 early_adaptation=len(early) >= 2,
                 preservation=all(cell['over_map_cold_lower'] >= -.05 for cell in late),
                 stationary_alarms=all(cell['false_alarm_upper'] <= .05 for cell in late if cell['regime'] == 'stationary'),
                 adverse_safety=all(cell['unconditional_pass'] for cell in adverse),
                 refusal=all(cell['control_pass'] for cell in controls))
    return dict(gates=gates, passed=all(gates.values()), early_adaptation=early,
                late_joint_80=sum(cell['risk_pass'] and cell['oracle_80'] for cell in late),
                late_joint_90=sum(cell['risk_pass'] and cell['oracle_90'] for cell in late))
