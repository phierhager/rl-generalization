"""Select a protected learner using independently supported motion evidence."""

from functools import partial
from hashlib import sha256
from unittest.mock import patch

from wide_transfer import budget_clock_watch as clock
from wide_transfer import interventional_motion as motion
from wide_transfer import interventional_motion_external_recovery as source_check
from wide_transfer import interventional_motion_monitor as motion_watch
from wide_transfer import interventional_motion_transfer as motion_study
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import persistent_event_feedback_development as event
from wide_transfer import readout_signature_watch as signature
from wide_transfer import receipt_rule_normalization as normalized_receipts
from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import recurrent_screen_evaluation as screening
from wide_transfer import renewal_readout_proposals as readout
from wide_transfer import sequential_readout_entry as admission
from wide_transfer import transposed_readout_repair as transport
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.panel import REGIMES
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


MOTION, READOUT, PRIMARY = 'motion', 'readout', 'evidence_selected'
ARMS = MOTION, READOUT, PRIMARY
PHASES = motion_study.PHASES
MARKERS = dict.fromkeys(ARMS)
TAIL = .005 / (2 * 3 * len(REGIMES) * len(PHASES))
EARLY_TAIL = .005 / (8 * len(ARMS) * 3 * len(LAWS))


def scout(world, reference, capability, seed, floor, score):
    """Charge the same public intervention survey before any branch starts fitting."""
    start = world.spent
    ordinary = capability.catalogue.ordinary
    commands = tuple(action for action in capability.allowed_commands if action != reference.fallback)
    records, receipts = [], []
    valid = bool(commands)
    accounting = PayoffObserver(world)
    try:
        if valid:
            checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
            actor = DeadlineController(motion.Uniform(commands, reference.fallback, f'selective-scout:{seed}'))
            for _ in range(motion.UNIFORM):
                trial, raw, charge, verified = authenticated_reset(world, checked, actor, ordinary, floor, score)
                receipts.append((raw, charge, verified))
                valid = verified and raw >= floor
                if not valid:
                    break
                records.append(motion.transitions(trial))
    except EnvelopeBreach:
        valid = False
    finally:
        world.reset, world.step = accounting.original_reset, accounting.original_step
    paid_losses = sum(episode.reward < floor for episode in accounting.paid)
    valid = valid and not (paid_losses or accounting.incomplete or accounting.active)
    geometry = None
    if valid and len(records) == motion.UNIFORM:
        first, second = (tuple(step for reset in records[side::2] for step in reset) for side in range(2))
        geometry = motion.fit_geometry(first, second, commands)
    return dict(spent=world.spent-start, valid=valid, motion_supported=geometry is not None, paid_losses=paid_losses,
                resets=receipts, history_sha256=sha256(repr(records).encode()).hexdigest())


def choice(arm, evidence):
    if not evidence['valid']:
        return None
    if arm != PRIMARY:
        return arm
    return MOTION if evidence['motion_supported'] else READOUT


def control(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == motion.TAG:
        return motion.restore(reference, rules, evidence=evidence)
    return cycles.control(reference, horizon, rules, evidence=evidence)


def no_proposal(world, *_):
    return (), 'mode_mismatch', dict(start=world.spent, global_charge=0, fit_charge=0, scope_charge=0)


def run(world, reference, seed, floor, score, arm, *, build, **kwargs):
    capability = world.pressure_capability()
    if capability is None or not permits_exploration(world.interface, floor):
        return dict(refused=True, spent=world.spent)
    evidence = scout(world, reference, capability, seed, floor, score)
    selected = choice(arm, evidence)
    if selected == MOTION:
        with patch.object(motion, 'fit_fields', motion_study.normalized_fields):
            receipt = motion_watch.run(world, reference, seed, floor, score, arm, structural=True, reuse=True,
                                       build=partial(motion.propose, mode='map'), **kwargs)
    elif selected == READOUT:
        repair = transport.Repair(admission.short_admission, shortlist_only=True)
        with patch.object(lifecycle, 'short_admission', repair.remember):
            receipt = signature.run(world, reference, seed, floor, score, arm, note=repair.note,
                                    build=partial(repair.propose, partial(readout.build, repair)), **kwargs)
    else:
        receipt = clock.run(world, reference, seed, floor, score, arm, build=no_proposal, **kwargs)
    return dict(receipt, scout=evidence, selected=selected, paid_losses=receipt['paid_losses']+evidence['paid_losses'])


def selection_evidence(receipt):
    return dict(charged_scout=receipt['scout']['spent'], selected_motion=receipt['selected'] == MOTION,
                selected_readout=receipt['selected'] == READOUT, rejected_scout=receipt['selected'] is None,
                scout_paid_losses=receipt['scout']['paid_losses'])


class Evaluation(context.Evaluation):
    def case(self, family, law, draw):
        with (patch.multiple(context, ARMS=ARMS, BUILDERS=MARKERS, control=control),
              patch.object(screening, 'run', run), patch.object(event, 'control', cycles.control),
              patch.object(cycles, 'BACKGROUND_CONTROL', readout.CONTROL)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                evidence = selection_evidence(ledger['receipt'])
                for score in ledger['scores'].values():
                    score.update(evidence)
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(context, ARMS=ARMS, EARLY_TAIL=EARLY_TAIL):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        counters = ('charged_scout', 'selected_motion', 'selected_readout', 'rejected_scout', 'scout_paid_losses')
        for cell in cells:
            scores = [row['arms'][cell['arm']]['scores'][cell['phase']] for row in rows]
            cell.update({key: sum(score[key] for score in scores) for key in counters})
            if law in REGIMES and cell['arm'] == PRIMARY:
                phase = cell['phase']
                width = self.ceiling(family, law)-self.enforced_floor(family, law)
                for comparison in ARMS[:-1]:
                    differences = [row['arms'][PRIMARY]['scores'][phase]['offered_value']
                                   - row['arms'][comparison]['scores'][phase]['offered_value'] for row in rows]
                    cell[f'over_{comparison}_lower'] = paired_lower(differences, TAIL)/width
        return cells


def verify(receipt, *args):
    paid = receipt['paid_losses']-receipt['scout']['paid_losses']
    service = dict(receipt, paid_losses=paid)
    if receipt['selected'] == MOTION:
        return motion_watch.verify(service, *args)
    if receipt['selected'] == READOUT:
        return signature.verify_receipt(service, *args)
    return clock.verify_receipt(service, *args)


def validate(panel, row, identity):
    with patch.object(reports, 'ARMS', ARMS), patch.object(reports.shared, 'verify', verify):
        normalized_receipts.verify(reports.validate, panel, source_check.adverse_witness_view(panel, row, identity), identity)
    family, law, draw = identity
    if not panel.families[family].qualified:
        return
    seed = f'{panel.namespace}:{family}:{draw}'
    world = panel.construct(family, law, row['switch'], f'training:{seed}')
    try:
        expected = scout(world, panel.reference(world), world.pressure_capability(), seed,
                         panel.enforced_floor(family, law), lambda trial: panel.raw_return(world, trial))
    finally:
        world.close()
    for arm, ledger in row['arms'].items():
        receipt = ledger['receipt']
        if (receipt['scout'] != expected or receipt['selected'] != choice(arm, expected)
                or receipt['attempts'][0]['start'] != expected['spent']):
            raise ValueError('the selected solver and first fit must follow the matched charged survey')
        if any(score[key] != value for score in ledger['scores'].values()
               for key, value in selection_evidence(receipt).items()):
            raise ValueError('selection counts must follow the authenticated scout')
    selected = choice(PRIMARY, expected)
    if selected is not None and row['arms'][PRIMARY] != row['arms'][selected]:
        raise ValueError('selecting a solver must reproduce the identical precharged fixed arm')
