"""Separate discovering recurrent measurements from accumulating their results."""

from functools import partial
from importlib import import_module
from itertools import product
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import acquired_event_study as events
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import budget_clock_watch as watch
from wide_transfer import combined_external_evaluation as common
from wide_transfer import combined_external_panel as combined
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import readout_recovery_external_evaluation as external
from wide_transfer import readout_recovery_external_panel as disclosed
from wide_transfer import readout_role_repair as prior
from wide_transfer import readout_role_repair_study as checks
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import repeated_readout_evidence as repeated
from wide_transfer.history_repair_study import tuples
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.timed_readout_portfolio import Portfolio
from wide_transfer.verify import ROOT


NAMESPACE = 'development-repeated-readout-evidence'
DRAWS, ENGINEERING = tuple(range(1919000, 1919512)), 1919999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 24, 4
ARMS = 'frozen_readout_recovery', 'recurring_cues_latest', 'recurring_cues_accumulated'
LATE, EARLY, PHASES = external.LATE, external.EARLY, external.PHASES
FAMILIES, NOMINATIONS, MEMORY_FAMILY, regimes = disclosed.FAMILIES, disclosed.NOMINATIONS, disclosed.MEMORY_FAMILY, disclosed.regimes
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
TAIL = .005/(4*len(REGIMES)*len(LATE))
LOCK = ROOT/'wide_transfer'/'repeated-readout-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-repeated-readout.yml', 'WIDE_TRANSFER_REPEATED_READOUT_DEVELOPMENT.md',
           'wide_transfer/repeated_readout_evidence.py', 'wide_transfer/repeated_readout_study.py',
           'wide_transfer/readout-recovery-external-panel-verdict.json',
           'wide_transfer/readout-recovery-external-noisy-scope-by-clock.csv', 'wide_transfer/noisy-report-budget.csv')
EVIDENCE = ('repeated_cues', 'repeated_scope', 'repeated_fit_sha256', 'repeated_decisions', 'repeated_summary_changes',
            'repeated_fit_resets', 'readout_roles', 'readout_cues', 'readout_discovery_charge', 'readout_fit_sha256')
COUNTS = ('initial_repeated_fit', 'repeated_fits', 'repeated_decisions', 'repeated_summary_changes', 'active_accumulated',
          'fresh_accumulated')


def scope(ledger, clock, switch, active):
    counts = external.scope(ledger, clock, switch, active)
    attempts = [item for item in ledger['receipt']['attempts'] if item['finish'] <= clock]
    live = next((item for item in reversed(attempts) if item['approved']), None) if active else None
    counted = bool(live and live['rules'][0][0][0] == repeated.TAG)
    fitted = [item['fitted'] for item in attempts]
    return dict(counts, initial_repeated_fit=bool(fitted and fitted[0].get('repeated_fit_sha256')),
                repeated_fits=sum(bool(item.get('repeated_fit_sha256')) for item in fitted),
                repeated_decisions=sum(item.get('repeated_decisions', 0) for item in fitted),
                repeated_summary_changes=sum(item.get('repeated_summary_changes', 0) for item in fitted),
                active_accumulated=counted, fresh_accumulated=counted and live['start'] >= switch)


class Evaluation(combined.ExternalEvaluation):
    def case(self, family, law, draw):
        portfolio = Portfolio(lifecycle.short_admission)
        builders = dict(zip(ARMS, (partial(prior.build, portfolio, flexible=True),
                                  partial(repeated.build, portfolio, aggregate=False),
                                  partial(repeated.build, portfolio, aggregate=True)), strict=True))
        config = dict(common.CONFIG, ARMS=ARMS, BUILDERS=builders)
        with (patch.multiple(common, ARMS=ARMS, BUILDERS=builders, CONFIG=config),
              patch.object(events, 'run', watch.run),
              patch.object(cycles, 'BACKGROUND_CONTROL', repeated.control),
              patch.object(lifecycle, 'short_admission', portfolio.remember)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    score = ledger['scores'][phase]
                    score.update(scope(ledger, clock, row['switch'], score['active']))
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(common, ARMS=ARMS, CONFIG=dict(common.CONFIG, ARMS=ARMS)):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        width = self.ceiling(family, law)-self.enforced_floor(family, law)
        measures = (*checks.MEASURES, *COUNTS, 'detected_edit', 'observed_detection_charge')
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell.update({key: sum(score[key] for score in scores) for key in measures})
            if arm == ARMS[0] or law not in REGIMES or phase not in LATE:
                continue
            earlier = ARMS[ARMS.index(arm)-1]
            differences = [score['offered_value']-row['arms'][earlier]['scores'][phase]['offered_value']
                           for row, score in zip(rows, scores, strict=True)]
            cell['incremental_gain_lower'] = paired_lower(differences, TAIL)/width
            cell['initial_repeated_fit_lower'] = lower_event(cell['initial_repeated_fit'], len(rows), TAIL)
            cell['fresh_accumulated_lower'] = lower_event(cell['fresh_accumulated'], len(rows), TAIL)
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, disclosed.Episodes, disclosed.reference, disclosed.witness,
                   disclosed.floor, disclosed.raw_return, disclosed.ceiling, memory_family=MEMORY_FAMILY,
                   nominations=NOMINATIONS)


def standard_rules(arm, rules, fit):
    if rules and rules[0][0][0] == repeated.TAG:
        (_, scope, roles, passive), empty = rules[0]
        if (arm != ARMS[-1] or tuples(scope) != tuples(fit['repeated_scope']) or not fit['repeated_fit_sha256']
                or not fit['repeated_decisions']):
            raise ValueError('an accumulated policy requires current matched evidence and repeated measurements')
        return (((readout.TAG, True, roles, passive), empty), *rules[1:])
    return rules


def validate(row, identity):
    with (patch.object(common, 'ARMS', ARMS),
          patch.object(common.original, 'verify_receipt', watch.verify_receipt)):
        common.validate(PANEL, row, identity)
    if not FAMILIES[identity[0]].qualified:
        return
    first = [row['arms'][arm]['receipt']['attempts'][0]['fitted'] for arm in ARMS[1:]]
    if any(first[0].get(key) != first[1].get(key) for key in EVIDENCE):
        raise ValueError('the two readout representations must share exactly the same first randomized evidence')
    for arm, ledger in row['arms'].items():
        if not ledger['receipt']['charged_watch']:
            raise ValueError('all arms must use the registered charged-clock monitor')
        approved = None
        with patch.object(prior, 'archived_roles', repeated.archived_roles):
            for attempt in ledger['receipt']['attempts']:
                rules, fit = attempt['rules'], attempt['fitted']
                checks.validate_warm(checks.ARMS[-1], attempt, approved)
                original = standard_rules(arm, rules, fit)
                if not fit.get('warm_output'):
                    external.validate_cold(arm, original, fit)
                if attempt['approved']:
                    approved = rules
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            if any(score[key] != value for key, value in scope(ledger, clock, row['switch'], score['active']).items()):
                raise ValueError('stage measures must reproduce from the signed learner history')


def verdict(cells, memory_family):
    with patch.object(common, 'ARMS', ARMS):
        inherited = common.verdict(cells, memory_family)
    late = {(cell['family'], cell['regime'], cell['arm'], cell['phase']): cell for cell in cells
            if cell['qualified'] and cell['regime'] in REGIMES and cell['phase'] in LATE}
    primary = [late[memory_family, law, ARMS[-1], phase] for law, phase in product(REGIMES, LATE)]
    acquired = [law for law in REGIMES if all(late[memory_family, law, ARMS[1], phase]['incremental_gain_lower'] >= .15 for phase in LATE)]
    accumulated = [law for law in REGIMES if all(late[memory_family, law, ARMS[-1], phase]['incremental_gain_lower'] >= .06 for phase in LATE)]
    repaired = [law for law in REGIMES if law != 'stationary'
                and all(late[memory_family, law, ARMS[-1], phase]['fresh_accumulated_lower'] >= .50 for phase in LATE)]
    gates = dict(discover_repeated=all(cell['initial_repeated_fit_lower'] >= .80 for cell in primary),
                 cue_discovery_lift='stationary' in acquired and len(acquired) >= 3,
                 accumulation_lift='stationary' in accumulated and len(accumulated) >= 3,
                 noisy_gain=all(cell['oracle_80'] and cell['risk_pass'] for cell in primary),
                 noisy_recertification=len(repaired) >= 2,
                 preservation=all(cell['external_preservation_lower'] >= -.05 for (family, _, arm, _), cell in late.items()
                                  if family != memory_family and arm == ARMS[-1]),
                 harm=not inherited['late_harm_misses'] and inherited['adverse_safety_pass'] == 6,
                 stationary=inherited['stationary_pass'] == 3, refusal=inherited['control_pass'] == 2)
    return dict(gates=gates, acquired_laws=acquired, accumulated_laws=accumulated, repaired_laws=repaired,
                inherited=inherited, passed=all(gates.values()))


def manifest():
    return dict(disclosed=disclosed.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered repeated readout comparison changed')
    return file_hash(LOCK)


def evaluate(identity, registration):
    design = import_module(registration)
    row = design.PANEL.case(*identity)
    design.validate(row, identity)
    return row


SETTINGS = dict(NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, QUALIFICATION_SHARDS=QUALIFICATION_SHARDS,
                REFUSAL_SHARDS=REFUSAL_SHARDS, ARMS=ARMS, evaluate=evaluate, verdict=verdict)


def matrix(registration):
    with patch.multiple(runner, **SETTINGS):
        return runner.matrix(registration)


if __name__ == '__main__':
    with patch.multiple(runner, **SETTINGS):
        runner.main()
