"""Evaluate learned readout lifetimes and independently recertified repairs on new families."""

from functools import partial
from importlib import import_module
from unittest.mock import patch

from wide_transfer import acquired_event_study as events, budget_clock_watch as clock
from wide_transfer import combined_external_evaluation as common, observable_cycle_feedback as cycles
from wide_transfer import contextual_readout_contrasts as pooled, readout_history_contrasts as history
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import readout_signature_watch as signature, receipt_rule_normalization as audit
from wide_transfer import recurrent_failure_budget_development as lifecycle, renewal_readout_proposals as renewal
from wide_transfer import repeated_readout_evidence as repeated, sequential_readout_entry as admission
from wide_transfer import transposed_readout_repair as transport
from wide_transfer.panel import REGIMES
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.timed_readout_portfolio import Portfolio


NAMESPACE = 'external-readout-lifetime-and-repair'
DRAWS, ENGINEERING = tuple(range(1286000, 1287024)), 1287999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8
ARMS = 'recurring_readouts', 'selected_readouts', 'directed_renewal'
PRIMARY = ARMS[-1]
READOUTS = frozenset((history.TAG, pooled.TAG, repeated.TAG))
TAIL = .005 / 3


def evidence_at(ledger, clock_at, switch, active):
    receipt = ledger['receipt']
    finished = [entry for entry in receipt['attempts'] if entry['finish'] <= clock_at]
    live = next((entry for entry in reversed(finished) if entry['approved']), None) if active else None
    tag = live['rules'][0][0][0] if live else ''
    fresh = bool(live and live['start'] >= switch)
    return dict(readout_active=tag in READOUTS,
                renewed_memory=tag == repeated.TAG,
                fresh_readout=fresh and tag in READOUTS,
                early_current_law=fresh,
                transported=bool(live and live['fitted'].get('exchange_selected')))


class Evaluation(common.Evaluation):
    def case(self, family, law, draw):
        fixed = Portfolio(lifecycle.short_admission)
        rapid = transport.Repair(admission.short_admission, shortlist_only=True)
        repairing = partial(rapid.propose, partial(renewal.build, rapid))
        builders = dict(zip(ARMS, (partial(repeated.build, fixed, aggregate=True), partial(renewal.build, fixed), repairing),
                            strict=True))
        config = dict(common.CONFIG, ARMS=ARMS, BUILDERS=builders)

        def launch(world, reference, seed, floor, score, arm, **kwargs):
            portfolio = rapid if kwargs['build'] is repairing else fixed
            driver = partial(signature.run, note=rapid.note) if portfolio is rapid else clock.run
            with patch.object(lifecycle, 'short_admission', portfolio.remember):
                return driver(world, reference, seed, floor, score, arm, **kwargs)

        with (patch.multiple(common, ARMS=ARMS, BUILDERS=builders, CONFIG=config),
              patch.object(events, 'run', launch), patch.object(cycles, 'BACKGROUND_CONTROL', renewal.CONTROL)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, moment in zip(common.PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    score = ledger['scores'][phase]
                    score.update(evidence_at(ledger, moment, row['switch'], score['active']))
        return row

    def aggregate(self, family, law, rows):
        config = dict(common.CONFIG, ARMS=ARMS)
        with (patch.multiple(common, ARMS=ARMS, CONFIG=config),
              patch.object(common.cyclic, 'FAMILIES', self.families),
              patch.multiple(events, floor=self.enforced_floor, ceiling=self.ceiling)):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return [dict(cell, arm=None, phase=None) for cell in cells]
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            for key in ('readout_active', 'renewed_memory', 'fresh_readout', 'early_current_law', 'transported'):
                cell[key] = sum(score[key] for score in scores)
            if phase == common.EARLY and law == self.nominations.get(family) and arm == PRIMARY:
                cell['early_current_law_lower'] = lower_event(cell['early_current_law'], len(rows), TAIL)
        return cells


def validate(panel, row, identity):
    with (patch.object(common, 'ARMS', ARMS), patch.object(common.original, 'verify_receipt', signature.verify_receipt)):
        audit.verify(common.validate, panel, row, identity)
    if not panel.families[identity[0]].qualified:
        return
    first = []
    for arm, ledger in row['arms'].items():
        receipt = ledger['receipt']
        if not receipt['charged_watch'] or ('signature_entry' in receipt) != (arm == PRIMARY):
            raise ValueError('each arm requires its registered withdrawal evidence')
        for phase, moment in zip(common.PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            if any(score[key] != value for key, value in evidence_at(ledger, moment, row['switch'], score['active']).items()):
                raise ValueError('readout composition and renewal must follow the signed policy chronology')
        if arm != ARMS[0]:
            first.append(receipt['attempts'][0]['fitted'])
        if arm == PRIMARY:
            for attempted in receipt['attempts']:
                if attempted['approved'] and not attempted['audit'].get('sequential_gain'):
                    raise ValueError('every directed renewal needs independent sequential entry evidence')
    evidence = ('readout_roles', 'readout_validated', 'history_survey_sha256', 'history_fit_sha256',
                'history_selected_mode', 'renewed_scope')
    if tuple(first[0].get(key) for key in evidence) != tuple(first[1].get(key) for key in evidence):
        raise ValueError('the timing comparison must begin with the same learned representation')


def verdict(cells, memory_family):
    with patch.object(common, 'ARMS', ARMS):
        result = common.verdict(cells, memory_family)
    early = [row for row in cells if 'early_current_law_lower' in row]
    if len(early) != 3 or any(row['regime'] not in REGIMES for row in early):
        raise ValueError('the test requires exactly three nominated edit assessments')
    early_pass = [(row['family'], row['regime']) for row in early
                  if row['oracle_80'] and row['risk_pass'] and row['early_current_law_lower'] >= .50]
    gates = dict(late_gain=result['joint_80'] == 15,
                 early_recovery=len(early_pass) >= 2,
                 safety=not result['late_harm_misses'] and result['adverse_safety_pass'] == 6,
                 stationary_alarms=result['stationary_pass'] == 3, refusal=result['control_pass'] == 2,
                 preservation=not result['preservation_misses'])
    return dict(result, directed_renewal_gates=gates, early_recovery_nominations=early_pass,
                qualified_directed_renewal=all(gates.values()))


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    validate(panel, row, identity)
    return row


SETTINGS = dict(NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, QUALIFICATION_SHARDS=QUALIFICATION_SHARDS,
                REFUSAL_SHARDS=REFUSAL_SHARDS, ARMS=ARMS, verdict=verdict, evaluate=evaluate)


def matrix(registration):
    with patch.multiple(runner, **SETTINGS):
        return runner.matrix(registration)


if __name__ == '__main__':
    with patch.multiple(runner, **SETTINGS):
        runner.main()
