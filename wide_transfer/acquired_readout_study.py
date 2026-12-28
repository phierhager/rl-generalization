"""Test action-linked readouts on disclosed families with fresh chronological draws."""

from functools import partial
from importlib import import_module
from itertools import product
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import combined_external_evaluation as previous
from wide_transfer import combined_external_panel as supplier
from wide_transfer import cyclic_archive_external_panel as leak
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import persistent_event_external_panel as assay
from wide_transfer import persistent_event_external_study as runner
from wide_transfer.combined_evidence_feedback import build as frozen
from wide_transfer.history_repair_study import tuples
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


NAMESPACE = 'development-acquired-readout-roles'
DRAWS, ENGINEERING = tuple(range(1916000, 1916512)), 1916999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 24, 4
ARMS = 'frozen_combined', 'surveyed_tokens', 'verified_timing'
LATE, EARLY, PHASES = previous.LATE, previous.EARLY, previous.PHASES
BUILDERS = dict(zip(ARMS, (frozen, partial(readout.build, timing=False), partial(readout.build, timing=True)), strict=True))
CONFIG = dict(previous.CONFIG, ARMS=ARMS, BUILDERS=BUILDERS)
PAIR_TASKS = leak.MEMORY_FAMILY, supplier.MEMORY_FAMILY
MEMORY_FAMILY, REFUSAL = leak.MEMORY_FAMILY, leak.REFUSAL
REGISTRIES = {leak.MEMORY_FAMILY: leak, supplier.MEMORY_FAMILY: supplier, assay.MEMORY_FAMILY: assay, REFUSAL: leak}
FAMILIES = {family: registry.FAMILIES[family] for family, registry in REGISTRIES.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
NOMINATIONS = {leak.MEMORY_FAMILY: 'objective', supplier.MEMORY_FAMILY: 'actions', assay.MEMORY_FAMILY: 'dynamics'}
TAIL = .005/(len(NOMINATIONS)*len(REGIMES)*len(LATE)*2)
LOCK = ROOT/'wide_transfer'/'acquired-readout-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-acquired-readout-roles.yml', 'WIDE_TRANSFER_ACQUIRED_READOUT_DEVELOPMENT.md',
           'wide_transfer/acquired_readout_roles.py', 'wide_transfer/acquired_readout_study.py',
           'wide_transfer/cyclic-archive-external-panel-verdict.json', 'wide_transfer/differential-readout-recurrence.csv')


def regimes(family):
    return REGISTRIES[family].regimes(family)


def construct(family, law, switch, seed):
    return REGISTRIES[family].Episodes(family, law, switch, seed)


def reference(world):
    return REGISTRIES[world.family].reference(world)


def witness(world, law):
    return REGISTRIES[world.family].witness(world, law)


def floor(family, law):
    return REGISTRIES[family].enforced_floor(family, law)


def ceiling(family, law):
    return REGISTRIES[family].ceiling(family, law)


def readout_scope(ledger, clock, switch, active):
    fits = [attempt for attempt in ledger['receipt']['attempts'] if attempt['finish'] <= clock]
    approved = [attempt for attempt in fits if attempt['approved']]
    first = fits[0]['fitted'] if fits else {}
    live = approved[-1] if active else None
    count = len(live['fitted'].get('readout_roles', ())) if live is not None else 0
    return dict(active_readout_roles=count, first_pair=first.get('readout_validated', False)
                and len(first['readout_roles']) == readout.MAX_ROLES,
                recertified_readout=bool(count and live['start'] >= switch),
                fit_new_token_visits=sum(attempt['fitted'].get('readout_unseen_visits', 0) for attempt in fits),
                fit_readout_losses=sum(attempt['fitted'].get('readout_fit_losses', 0) for attempt in fits))


class Evaluation(supplier.ExternalEvaluation):
    def case(self, family, law, draw):
        with (patch.multiple(previous, ARMS=ARMS, BUILDERS=BUILDERS, CONFIG=CONFIG),
              patch.object(cycles, 'BACKGROUND_CONTROL', readout.control)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    score = ledger['scores'][phase]
                    score.update(readout_scope(ledger, clock, row['switch'], score['active']))
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(previous, ARMS=ARMS, CONFIG=CONFIG):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        width = self.ceiling(family, law)-self.enforced_floor(family, law)
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            for key in ('active_readout_roles', 'first_pair', 'recertified_readout', 'fit_new_token_visits', 'fit_readout_losses'):
                cell[key] = sum(score[key] for score in scores)
            cell['active_pair'] = sum(score['active_readout_roles'] == readout.MAX_ROLES for score in scores)
            if arm == ARMS[-1] and phase in LATE and law in REGIMES:
                cell['first_pair_lower'] = lower_event(cell['first_pair'], len(rows), TAIL)
                cell['recertified_readout_lower'] = lower_event(cell['recertified_readout'], len(rows), TAIL)
                matched = [score['offered_value']-row['arms'][ARMS[1]]['scores'][phase]['offered_value']
                           for row, score in zip(rows, scores, strict=True)]
                cell['timing_lift_lower'] = paired_lower(matched, TAIL)/width
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, construct, reference, witness, floor, raw_return, ceiling,
                   memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


def validate(row, identity):
    with patch.object(previous, 'ARMS', ARMS):
        previous.validate(PANEL, row, identity)
    if not FAMILIES[identity[0]].qualified:
        return
    initial = [row['arms'][arm]['receipt']['attempts'][0]['fitted'] for arm in ARMS[1:]]
    shared = ('global_charge', 'readout_roles', 'readout_cues', 'readout_ordinary', 'readout_omitted', 'readout_validated',
              'readout_fit_resets', 'readout_fit_losses', 'readout_fit_sha256', 'readout_unseen_visits')
    if any(initial[0][key] != initial[1][key] for key in shared):
        raise ValueError('both readout treatments must use identical initial protected fit evidence')
    for arm, ledger in row['arms'].items():
        for attempt in ledger['receipt']['attempts']:
            rules, fitted = attempt['rules'], attempt['fitted']
            if rules and rules[0][0][0] == readout.TAG:
                if (not fitted['readout_validated'] or fitted['readout_fit_resets'] != readout.FIT_RESETS
                        or any(fitted['readout_omitted']) or not fitted['readout_fit_sha256']
                        or tuples(rules[0][0][2]) != tuples(fitted['readout_roles'])
                        or rules[0][0][1] != (arm == ARMS[-1])):
                    raise ValueError('readout candidates require a checked producing intervention and matched fit')
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            chronology = readout_scope(ledger, clock, row['switch'], score['active'])
            if any(score[key] != value for key, value in chronology.items()):
                raise ValueError('discovery, use, and recertification must match the chronological ledger')


def verdict(cells, memory_family):
    with patch.object(previous, 'ARMS', ARMS):
        inherited = previous.verdict(cells, memory_family)
    primary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
               if cell['qualified'] and cell['arm'] == ARMS[-1]}
    pairs = [primary[family, law, phase] for family, law, phase in product(PAIR_TASKS, REGIMES, LATE)]
    lifted = [law for law in REGIMES if all(primary[leak.MEMORY_FAMILY, law, phase]['timing_lift_lower'] >= .08
                                         for phase in LATE)]
    changed = [primary[family, NOMINATIONS[family], phase] for family, phase in product(PAIR_TASKS, LATE)]
    assay_cells = [primary[assay.MEMORY_FAMILY, law, phase] for law, phase in product(REGIMES, LATE)]
    gates = dict(joint_readout_gain=all(cell['risk_pass'] and cell['oracle_80'] for cell in pairs),
                 identify_pair=all(cell['first_pair_lower'] >= .80 for cell in pairs),
                 timing_adds_gain=len(lifted) >= 4,
                 fresh_recertification=all(cell['recertified_readout_lower'] >= .50 for cell in changed),
                 assay_preservation=all(cell['external_preservation_lower'] >= -.05 for cell in assay_cells),
                 harm=not inherited['late_harm_misses'] and inherited['adverse_safety_pass'] == 6,
                 stationary=inherited['stationary_pass'] == 3, refusal=inherited['control_pass'] == 2)
    return dict(gates=gates, passed=all(gates.values()), timing_gain_laws=lifted, inherited=inherited)


def manifest():
    return dict(held_out=leak.lock(), supplier=supplier.lock(), assay=assay.lock(),
                sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered acquired readout comparison has changed')
    return file_hash(LOCK)


def evaluate(identity, registration):
    experiment = import_module(registration)
    row = experiment.PANEL.case(*identity)
    experiment.validate(row, identity)
    return row


SETTINGS = dict(NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, QUALIFICATION_SHARDS=QUALIFICATION_SHARDS,
                REFUSAL_SHARDS=REFUSAL_SHARDS, ARMS=ARMS, verdict=verdict, evaluate=evaluate)


def matrix(registration):
    with patch.multiple(runner, **SETTINGS):
        return runner.matrix(registration)


if __name__ == '__main__':
    with patch.multiple(runner, **SETTINGS):
        runner.main()
