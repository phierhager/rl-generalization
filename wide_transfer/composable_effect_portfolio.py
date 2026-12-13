"""Compose checked local operations and scoped readings inside the protected portfolio."""

from functools import partial
from unittest.mock import patch

from wide_transfer import compact_readout_development as compact
from wide_transfer import contextual_readout_contrasts as contextual
from wide_transfer import evidence_selected_representation as selection
from wide_transfer import interventional_motion as motion
from wide_transfer import interventional_motion_monitor as spatial_service
from wide_transfer import interventional_motion_rebinding as spatial_binding
from wide_transfer import live_local_effect_development as spatial
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer import observed_effect_portfolio as previous
from wide_transfer import readout_alphabet_transport as alphabet
from wide_transfer import readout_history_proposals as history
from wide_transfer import readout_signature_watch as signature
from wide_transfer import receipt_rule_normalization as normalization
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer import recurrent_randomized_service as service
from wide_transfer import renewal_readout_proposals as readout
from wide_transfer import transposed_readout_repair as readout_repair


CONTROL, PRIMARY = 'observed_effects_frozen', 'composed_effects'
ARMS, PHASES = (CONTROL, PRIMARY), previous.PHASES
MARKERS = dict.fromkeys(ARMS)
PREVIOUS_RUN, PREVIOUS_CONTROL = previous.run, previous.control
SPATIAL_RUN, SPATIAL_BIND = spatial_service.run, spatial_binding.rebind
READOUT_BUILD = readout.build
TRANSPOSE, TRANSLATE = readout_repair.transposition, alphabet.translate
SIGNED_TAGS = signature.TAGS | {compact.TAG}
ARCHIVE_TAGS = alphabet.TAGS | {compact.TAG}
SHORT_FIT = 40


def control(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == compact.TAG:
        return compact.control(reference, horizon, rules, evidence=evidence)
    if rules and rules[0][0][0] == motion.TAG and len(rules) > 1:
        return spatial.control(reference, horizon, rules, evidence=evidence)
    return PREVIOUS_CONTROL(reference, horizon, rules, evidence=evidence)


def recorded_local_proposal(world, reference, capability, deadline, seed, floor, score, archived, *, reset):
    rules, status, charge = SPATIAL_BIND(world, reference, capability, deadline, seed, floor, score, archived, reset=reset)
    if rules and len(archived) > 1:
        return spatial.encode(rules, archived[1][0][1]), status, charge
    return rules, status, charge


def composed_motion(*args, build, **kwargs):
    with patch.object(spatial_binding, 'rebind', recorded_local_proposal):
        return SPATIAL_RUN(*args, build=partial(spatial.fitted, applied=True), **kwargs)


def compact_build(model, world, reference, capability, deadline, seed, floor, score):
    checker = compact.readout
    count = len(checker.pressures(capability))
    cap = world.interface.horizon + 1
    pressure = 2*service.SELECTION_RESETS + (count-1)*service.PRESSURE_RESETS
    old_need = checker.REFERENCE_RESETS + (history.MAX_ROLES+1)*checker.ABLATION_RESETS + checker.FIT_RESETS + pressure
    start = world.spent
    if start + old_need*cap <= deadline:
        return READOUT_BUILD(model, world, reference, capability, deadline, seed, floor, score)

    reserve = compact.REF + compact.SHARED + SHORT_FIT + 3*checker.ABLATION_RESETS
    trials = []

    def record(raw, charge, verified):
        trials.append((raw, charge, verified))

    rules, evidence = (), dict(status='fit_budget')
    if start + reserve*cap <= deadline:
        with patch.object(checker, 'FIT_RESETS', SHORT_FIT):
            rules, evidence = compact.propose(world, reference, seed, resegment=True, method='scoped',
                                               score=score, record=record)
    if 'roles' in evidence:
        evidence['roles'] = [(role.cue, role.command, role.delays, role.tokens) for role in evidence['roles']]
    invalid = any(not verified or raw < floor for raw, _, verified in trials)
    evidence = dict(evidence, resets=trials)
    return (((0., compact.TAG, rules),) if rules and not invalid else ()), (
        'mode_mismatch' if invalid else 'complete'), dict(
        start=start, global_charge=0, scope_charge=0, fit_charge=world.spent-start, compact=evidence)


def retag(rules, tag):
    (header, empty), *decisions = rules
    return (((tag, *header[1:]), empty), *decisions)


def with_compact_tag(transform, rules, *args):
    if rules[0][0][0] != compact.TAG:
        return transform(rules, *args)
    return retag(transform(retag(rules, contextual.TAG), *args), compact.TAG)


def run(world, reference, seed, floor, score, arm, *, build, **kwargs):
    if arm == CONTROL:
        return PREVIOUS_RUN(world, reference, seed, floor, score, previous.PRIMARY, build=build, **kwargs)
    with (patch.object(spatial_service, 'run', composed_motion),
          patch.object(readout, 'build', compact_build),
          patch.object(signature, 'TAGS', SIGNED_TAGS),
          patch.object(alphabet, 'TAGS', ARCHIVE_TAGS),
          patch.object(alphabet, 'translate', partial(with_compact_tag, TRANSLATE)),
          patch.object(readout_repair, 'TAGS', readout_repair.TAGS | {compact.TAG}),
          patch.object(readout_repair, 'transposition', partial(with_compact_tag, TRANSPOSE))):
        return PREVIOUS_RUN(world, reference, seed, floor, score, previous.PRIMARY, build=build, **kwargs)


class Evaluation(previous.Evaluation):
    def case(self, family, law, draw):
        with patch.multiple(previous, ARMS=ARMS, MARKERS=MARKERS, run=run, control=control):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            clocks = (*row['clocks'], row['early_clock'])
            for ledger in row['arms'].values():
                for phase, clock in zip(PHASES, clocks, strict=True):
                    ticket = live_at(ledger['timeline'], clock)
                    rules = ticket[1] if ticket else ()
                    score = ledger['scores'][phase]
                    score['local_operation_active'] = bool(rules and rules[0][0][0] == motion.TAG and len(rules) > 1)
                    score['compact_source_active'] = bool(rules and rules[0][0][0] == compact.TAG)
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(previous, ARMS=ARMS, PRIMARY=PRIMARY, CONTROL=CONTROL):
            cells = super().aggregate(family, law, rows)
        if self.families[family].qualified:
            for cell in cells:
                scores = [row['arms'][cell['arm']]['scores'][cell['phase']] for row in rows]
                for scope in ('local_operation_active', 'compact_source_active'):
                    cell[scope] = sum(score[scope] for score in scores)
        return cells


def verify(receipt, capability, floor, *args):
    for attempt in receipt['attempts']:
        source = attempt['fitted']
        compact_record = source.get('compact')
        if compact_record is not None:
            resets = compact_record['resets']
            if sum(charge for _,charge,_ in resets) > sum(source[key] for key in previous.CHARGES):
                raise ValueError('every protected compact source reset must be charged')
            if any(not verified or raw < floor for raw, _, verified in resets) and attempt['approved']:
                raise ValueError('an invalid source cannot release a compact policy')
    with patch.object(signature, 'TAGS', SIGNED_TAGS):
        return previous.verify(receipt, capability, floor, *args)


def validate(panel, row, identity):
    family, law, draw = identity
    with patch.object(reports, 'ARMS', ARMS), patch.object(reports.shared, 'verify', verify):
        view = previous.source_check.adverse_witness_view(panel, row, identity)
        normalization.verify(reports.validate, panel, view, identity)
    if panel.families[family].qualified:
        seed = f'{panel.namespace}:{family}:{draw}'
        world = panel.construct(family, law, row['switch'], f'training:{seed}')
        try:
            scout = previous.shared_scout(world, panel.reference(world), world.pressure_capability(), seed,
                                          panel.enforced_floor(family, law), lambda trial: panel.raw_return(world, trial))
        finally:
            world.close()
        for ledger in row['arms'].values():
            receipt = ledger['receipt']
            if (receipt['scout'] != scout or receipt['attempts'][0]['start'] != scout['spent']
                    or receipt['selected'] != selection.choice(selection.PRIMARY, scout)):
                raise ValueError('both portfolios must use the same independently reproduced scout')
            for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                ticket = live_at(ledger['timeline'], clock)
                rules = ticket[1] if ticket else ()
                score = ledger['scores'][phase]
                local = bool(rules and rules[0][0][0] == motion.TAG and len(rules) > 1)
                acquired = bool(rules and rules[0][0][0] == compact.TAG)
                if (score['local_operation_active'], score['compact_source_active']) != (local, acquired):
                    raise ValueError('reported effect availability must follow the signed release timeline')
