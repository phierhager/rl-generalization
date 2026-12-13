"""Use verified action effects to select a reusable type of feedback."""

from unittest.mock import patch

import numpy as np

from wide_transfer import evidence_selected_representation as previous
from wide_transfer import interventional_motion_external_recovery as source_check
from wide_transfer import interventional_motion_source_recovery as loss_check
from wide_transfer import numeric_feedback_candidate as numeric
from wide_transfer.numeric_feedback_intervention_development import encoding as numerical_encoding
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import persistent_event_feedback_development as event
from wide_transfer import receipt_rule_normalization as normalized_receipts
from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer import renewal_readout_proposals as readout
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS


CONTROL, PRIMARY = 'motion_or_readout', 'observed_effects'
ARMS, PHASES = (CONTROL, PRIMARY), previous.PHASES
MARKERS = dict.fromkeys(ARMS)
CHARGES = 'global_charge', 'scope_charge', 'fit_charge'
EARLY_TAIL = .005/(8*len(ARMS)*3*len(LAWS))
LIFT_TAIL = .005/(3*len(REGIMES)*len(PHASES))
BASE_SCOUT = previous.scout


def control(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == numeric.TAG:
        return numeric.restore(reference, rules, evidence=evidence)
    return previous.control(reference, horizon, rules, evidence=evidence)


def numerically_supported(fallback, model, *args):
    options, status, evidence = numeric.propose(*args)
    if options or status != 'complete':
        return options, status, evidence
    options, status, fitted = fallback(model, *args)
    costs = {key: fitted[key]+evidence[key] for key in CHARGES}
    source = {key: value for key, value in evidence.items() if key.startswith('numeric_')}
    return options, status, dict(fitted, **source, **costs, start=evidence['start'])


def shared_scout(world, reference, capability, seed, floor, score):
    paths = []
    transitions = previous.motion.transitions

    def capture(trial):
        path = transitions(trial)
        paths.append(path)
        return path

    with patch.object(previous.motion, 'transitions', capture):
        evidence = BASE_SCOUT(world, reference, capability, seed, floor, score)
    supported = False
    if evidence['valid'] and not evidence['motion_supported'] and paths and all(len(path) >= 17 for path in paths):
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        if len(commands) >= 3:
            supported = numerical_encoding(list(map(np.asarray, paths)), commands, 'event') is not None
    return dict(evidence, numerical_supported=supported)


def run(world, reference, seed, floor, score, arm, *, build, **kwargs):
    original = readout.build
    eligible = False

    def inspect(*args):
        nonlocal eligible
        evidence = shared_scout(*args)
        eligible = evidence['numerical_supported']
        return evidence

    def propose(model, *args):
        if arm == PRIMARY and eligible:
            return numerically_supported(original, model, *args)
        return original(model, *args)

    with patch.object(previous, 'scout', inspect), patch.object(readout, 'build', propose):
        return previous.run(world, reference, seed, floor, score, previous.PRIMARY, build=build, **kwargs)


def scope(ledger, clock, switch):
    receipt = ledger['receipt']
    ticket = live_at(ledger['timeline'], clock)
    available = ticket is not None and ticket[1][0][0][0] == numeric.TAG
    finished = [attempt for attempt in receipt['attempts'] if attempt['finish'] <= clock]
    certified = next((attempt for attempt in reversed(finished) if attempt['approved']), None)
    return dict(previous.selection_evidence(receipt),
                numerical_supported=receipt['scout']['numerical_supported'],
                numerical_fit=any('numeric_resets' in attempt['fitted'] for attempt in finished),
                numerical_active=available, fresh_numerical=bool(available and certified['start'] >= switch))


class Evaluation(context.Evaluation):
    def case(self, family, law, draw):
        with (patch.multiple(context, ARMS=ARMS, BUILDERS=MARKERS, control=control),
              patch.object(screening, 'run', run), patch.object(event, 'control', cycles.control),
              patch.object(cycles, 'BACKGROUND_CONTROL', readout.CONTROL)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            clocks = (*row['clocks'], row['early_clock'])
            for ledger in row['arms'].values():
                for phase, moment in zip(PHASES, clocks, strict=True):
                    ledger['scores'][phase].update(scope(ledger, moment, row['switch']))
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(context, ARMS=ARMS, EARLY_TAIL=EARLY_TAIL):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        keys = ('charged_scout', 'selected_motion', 'selected_readout', 'rejected_scout', 'scout_paid_losses',
                'numerical_supported', 'numerical_fit', 'numerical_active', 'fresh_numerical')
        for cell in cells:
            phase, arm = cell['phase'], cell['arm']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell.update({key: sum(score[key] for score in scores) for key in keys})
            if law in REGIMES and arm == PRIMARY:
                width = self.ceiling(family, law)-self.enforced_floor(family, law)
                gain = [row['arms'][PRIMARY]['scores'][phase]['offered_value']
                        -row['arms'][CONTROL]['scores'][phase]['offered_value'] for row in rows]
                cell['portfolio_lift_lower'] = paired_lower(gain, LIFT_TAIL)/width
        return cells


def verify(receipt, capability, floor, *args):
    checked = []
    for attempt in receipt['attempts']:
        fitted, audit = attempt['fitted'], attempt['audit']
        if 'numeric_resets' in fitted:
            charges = sum(fitted[key] for key in CHARGES)
            if sum(row[1] for row in fitted['numeric_resets']) > charges:
                raise ValueError('all numerical resets need charged interactions')
            if fitted['numeric_status'] == 'ordinary_loss':
                raw, _, verified = fitted['numeric_resets'][-1]
                if not loss_check.empty_fit_loss(audit) or not verified or raw >= floor:
                    raise ValueError('a numerical fitting withdrawal needs its recorded raw loss')
                attempt = dict(attempt, audit=dict(audit, status='proposal_missing'))
            if attempt['approved'] and attempt['rules'][0][0][0] == numeric.TAG:
                (controls, remained), (probes, frozen) = fitted['numeric_scope']
                if controls != numeric.CHALLENGES or probes != numeric.CHALLENGES or remained > 1 or frozen < 5:
                    raise ValueError('a live numerical rule requires the independently challenged commitment')
        checked.append(attempt)
    return previous.verify(dict(receipt, attempts=checked), capability, floor, *args)


def validate(panel, row, identity):
    with patch.object(reports, 'ARMS', ARMS), patch.object(reports.shared, 'verify', verify):
        normalized_receipts.verify(reports.validate, panel, source_check.adverse_witness_view(panel, row, identity), identity)
    family, law, draw = identity
    if not panel.families[family].qualified:
        return
    seed = f'{panel.namespace}:{family}:{draw}'
    world = panel.construct(family, law, row['switch'], f'training:{seed}')
    try:
        expected = shared_scout(world, panel.reference(world), world.pressure_capability(), seed,
                                panel.enforced_floor(family, law), lambda trial: panel.raw_return(world, trial))
    finally:
        world.close()
    if not expected['numerical_supported'] and row['arms'][CONTROL] != row['arms'][PRIMARY]:
        raise ValueError('selection must preserve the original learner when the numerical scope is unsupported')
    for arm, ledger in row['arms'].items():
        receipt = ledger['receipt']
        if (receipt['scout'] != expected or receipt['selected'] != previous.choice(previous.PRIMARY, expected)
                or receipt['attempts'][0]['start'] != expected['spent']):
            raise ValueError('the representations must share the independent charged scout')
        if arm == CONTROL and any('numeric_resets' in entry['fitted'] for entry in receipt['attempts']):
            raise ValueError('only the extended portfolio has the numerical candidate builder')
        clocks = (*row['clocks'], row['early_clock'])
        for phase, clock in zip(PHASES, clocks, strict=True):
            if any(ledger['scores'][phase][key] != value for key, value in scope(ledger, clock, row['switch']).items()):
                raise ValueError('the numerical stages must reproduce from the audited receipt')
