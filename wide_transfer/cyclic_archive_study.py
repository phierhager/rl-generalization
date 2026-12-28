"""Test earlier cyclic recertification with a frozen audit and fresh phase evidence."""

from functools import partial
from importlib import import_module
from itertools import product
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import combined_external_evaluation as previous
from wide_transfer import combined_external_panel as combined
from wide_transfer import cyclic_archive_feedback as archive
from wide_transfer import persistent_event_external_panel as initial
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import recurrent_context_transfer_evaluation as clocks
from wide_transfer.combined_evidence_feedback import build as full_refit
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


NAMESPACE = 'development-cyclic-archive-repair'
DRAWS, ENGINEERING = tuple(range(1914000, 1914768)), 1914999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 24, 4
ARMS = 'full_refit', 'matched_shortlist', 'archive_rotation'
LATE, EARLY, PHASES = previous.LATE, previous.EARLY, previous.PHASES
CYCLIC = initial.CONTINUOUS_FAMILY, combined.PUMP_FAMILY
MEMORY_FAMILY, REFUSAL = combined.MEMORY_FAMILY, combined.REFUSAL
REGISTRIES = {CYCLIC[0]: initial, CYCLIC[1]: combined, MEMORY_FAMILY: combined, REFUSAL: combined}
FAMILIES = {family: registry.FAMILIES[family] for family, registry in REGISTRIES.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
NOMINATIONS = {CYCLIC[0]: 'actions', CYCLIC[1]: 'dynamics', MEMORY_FAMILY: 'objective'}
EDITS = tuple(law for law in REGIMES if law != 'stationary')
TAIL = .005 / (2 * len(CYCLIC) * len(EDITS))
DEADLINE_TAIL = .005 / (len(CYCLIC) * len(EDITS))
LOCK = ROOT / 'wide_transfer' / 'cyclic-archive-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-cyclic-archive-development.yml', 'WIDE_TRANSFER_CYCLIC_ARCHIVE_DEVELOPMENT.md',
           'wide_transfer/cyclic_archive_feedback.py', 'wide_transfer/cyclic_archive_study.py',
           'wide_transfer/combined-external-panel-verdict.json', 'wide_transfer/observable-cycle-archive-compatibility.csv')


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


def repair_scope(ledger, switch, clock, active):
    attempts = ledger['receipt']['attempts']
    cutoff = switch + clocks.EARLY_WINDOW - 1
    timely = any(item['approved'] and item['start'] >= switch and item['finish'] <= cutoff
                 and previous.cyclic.cycle_policy(item['rules']) for item in attempts)
    finished = [item for item in attempts if item['finish'] <= clock]
    approvals = [item for item in finished if item['approved']]
    return dict(cycle_by_early_limit=timely,
                shortlist_fits=sum(bool(item['fitted'].get('phase_shortlist')) for item in finished),
                shortlist_charge=sum(item['fitted'].get('phase_shortlist_charge', 0) for item in finished),
                reused_waveform_active=bool(active and approvals[-1]['fitted'].get('reused_waveform')))


class Evaluation(combined.ExternalEvaluation):
    def case(self, family, law, draw):
        reuse = archive.CycleReplay(lifecycle.short_admission)
        builders = dict(zip(ARMS, (full_refit, partial(reuse.build, reuse=False), partial(reuse.build, reuse=True)),
                            strict=True))
        with (patch.multiple(previous, ARMS=ARMS, BUILDERS=builders, CONFIG=dict(previous.CONFIG, ARMS=ARMS, BUILDERS=builders)),
              patch.object(lifecycle, 'short_admission', reuse.remember)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    score = ledger['scores'][phase]
                    score.update(repair_scope(ledger, row['switch'], clock, score['active']))
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(previous, ARMS=ARMS, CONFIG=dict(previous.CONFIG, ARMS=ARMS)):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        span = self.ceiling(family, law) - self.enforced_floor(family, law)
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            for key in ('cycle_by_early_limit', 'shortlist_fits', 'shortlist_charge', 'reused_waveform_active'):
                cell[key] = sum(score[key] for score in scores)
            if arm == ARMS[-1] and phase == EARLY and family in CYCLIC and law in EDITS:
                cell['early_limit_cycle_lower'] = lower_event(cell['cycle_by_early_limit'], len(rows), DEADLINE_TAIL)
                for comparison in ARMS[:-1]:
                    contrasts = [score['offered_value']-row['arms'][comparison]['scores'][phase]['offered_value']
                                 for score, row in zip(scores, rows, strict=True)]
                    cell[f'early_lift_{comparison}_lower'] = paired_lower(contrasts, TAIL) / span
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, construct, reference, witness, floor, raw_return, ceiling,
                   memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


def validate(row, identity):
    with patch.object(previous, 'ARMS', ARMS):
        previous.validate(PANEL, row, identity)
    if not FAMILIES[identity[0]].qualified:
        return
    initial = [ledger['receipt']['attempts'][0] for ledger in row['arms'].values()]
    if any(launch != initial[0] for launch in initial[1:]):
        raise ValueError('every arm must share its original candidate and audit chronology')
    for arm, ledger in row['arms'].items():
        if any(item['fitted'].get('reused_waveform') for item in ledger['receipt']['attempts']) and arm != ARMS[-1]:
            raise ValueError('only the archive arm may select an archived waveform')
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            expected = repair_scope(ledger, row['switch'], clock, score['active'])
            if any(score[key] != value for key, value in expected.items()):
                raise ValueError('the repair measurements must match the chronological record')


def verdict(cells, memory_family):
    with patch.object(previous, 'ARMS', ARMS):
        inherited = previous.verdict(cells, memory_family)
    primary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
               if cell['qualified'] and cell['arm'] == ARMS[-1]}
    early = {(family, law): primary[family, law, EARLY] for family, law in product(CYCLIC, EDITS)}
    full_lift = [key for key, value in early.items() if value['early_lift_full_refit_lower'] >= .15]
    matched_lift = [key for key, value in early.items() if value['early_lift_matched_shortlist_lower'] >= .05]
    timely = [key for key, value in early.items() if value['early_limit_cycle_lower'] >= .75]
    late = [primary[family, law, phase] for family, law, phase in product(CYCLIC, REGIMES, LATE)]
    gates = dict(early_gain=len(full_lift) >= 6 and {family for family, _ in full_lift} == set(CYCLIC),
                 archive_lift=len(matched_lift) >= 4 and {family for family, _ in matched_lift} == set(CYCLIC),
                 early_recertification=len(timely) >= 6 and {family for family, _ in timely} == set(CYCLIC),
                 late_cyclic_gain=all(cell['oracle_80'] and cell['risk_pass'] for cell in late),
                 preservation=not inherited['preservation_misses'],
                 harm=not inherited['late_harm_misses'] and inherited['adverse_safety_pass'] == 6
                 and all(cell['unconditional_pass'] for cell in early.values()),
                 stationary=inherited['stationary_pass'] == 3, refusal=inherited['control_pass'] == 2)
    return dict(gates=gates, passed=all(gates.values()), early_lift_over_refit=sorted(full_lift),
                early_lift_over_shortlist=sorted(matched_lift), early_recertification=sorted(timely),
                inherited=inherited)


def manifest():
    return dict(previous=combined.lock(), absorber_tasks=initial.lock(),
                sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered cyclic archive comparison has changed')
    return file_hash(LOCK)


def evaluate(identity, registration):
    study = import_module(registration)
    row = study.PANEL.case(*identity)
    study.validate(row, identity)
    return row


SETTINGS = dict(NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, QUALIFICATION_SHARDS=QUALIFICATION_SHARDS,
                REFUSAL_SHARDS=REFUSAL_SHARDS, ARMS=ARMS, evaluate=evaluate, verdict=verdict)


def matrix(registration):
    with patch.multiple(runner, **SETTINGS):
        return runner.matrix(registration)


if __name__ == '__main__':
    with patch.multiple(runner, **SETTINGS):
        runner.main()
