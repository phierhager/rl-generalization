"""Test whether a retained reading can guide selection of a later probe."""

from functools import partial
from importlib import import_module
from itertools import product
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import adaptive_readout_producer as adaptive
from wide_transfer import combined_external_evaluation as previous
from wide_transfer import combined_external_panel as combined
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import timed_readout_external_panel as disclosed
from wide_transfer.history_repair_study import tuples
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.timed_readout_portfolio import Portfolio
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


NAMESPACE = 'development-adaptive-readout-producer'
DRAWS, ENGINEERING = tuple(range(1917000, 1917512)), 1917999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 24, 4
ARMS = 'frozen_timed_readout', 'matched_fixed_producer', 'memory_selected_producer'
LATE, EARLY, PHASES = previous.LATE, previous.EARLY, previous.PHASES
FAMILIES, NOMINATIONS, MEMORY_FAMILY = disclosed.FAMILIES, disclosed.NOMINATIONS, disclosed.MEMORY_FAMILY
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
TAIL = .005/(3*len(REGIMES)*len(LATE))
LOCK = ROOT/'wide_transfer'/'adaptive-readout-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-adaptive-readout-producer.yml', 'WIDE_TRANSFER_ADAPTIVE_READOUT_DEVELOPMENT.md',
           'wide_transfer/adaptive_readout_producer.py', 'wide_transfer/adaptive_readout_study.py',
           'wide_transfer/timed-readout-external-panel-verdict.json', 'wide_transfer/conditional-acquisition-diagnostic.csv')
FIT_FIELDS = ('alternate_producers', 'alternate_confirmed', 'fit_query_visits', 'fitted_query_states', 'selected_query_actions')
SHARED_EVIDENCE = ('readout_discovery_charge', 'readout_roles', 'readout_cues', 'readout_ordinary', 'readout_omitted', 'readout_validated',
                   'readout_fit_resets', 'readout_fit_losses', 'readout_fit_sha256', 'readout_unseen_visits', *FIT_FIELDS[:-1])
MEASUREMENTS = ('adaptive_policy_active', 'distinct_producers_active', 'fresh_adaptive_policy', 'fresh_distinct_producers',
                'verified_alternates', 'first_two_producers', 'fit_query_visits')


def regimes(family):
    return disclosed.regimes(family)


def build(portfolio, world, reference, capability, deadline, seed, floor, score, *, adapt):
    instrument = {}

    def fit(*args, timing):
        if not timing:
            raise ValueError('the experiment requires the existing timed readout representation')
        proposals, status, receipt = adaptive.build(*args, adaptive=adapt)
        instrument.update({name: receipt[name] for name in FIT_FIELDS})
        return proposals, status, receipt

    with patch.object(readout, 'build', fit):
        proposals, status, receipt = portfolio.compare(world, reference, capability, deadline, seed, floor, score, timed=True)
    return proposals, status, dict(receipt, **{name: value for name, value in instrument.items() if name not in receipt})


def scope(ledger, clock, switch, active):
    attempts = [attempt for attempt in ledger['receipt']['attempts'] if attempt['finish'] <= clock]
    approved = [attempt for attempt in attempts if attempt['approved']]
    live = approved[-1] if active else None
    joint = bool(live and live['rules'][0][0][0] == adaptive.TAG)
    distinct = bool(joint and live['fitted']['selected_query_actions'] == 2)
    fresh = bool(joint and live['start'] >= switch)
    first = attempts[0]['fitted'] if attempts else {}
    return dict(adaptive_policy_active=joint, distinct_producers_active=distinct, fresh_adaptive_policy=fresh,
                fresh_distinct_producers=fresh and distinct,
                verified_alternates=sum(item['fitted'].get('alternate_confirmed', 0) >= adaptive.ALTERNATE_RESETS-1 for item in attempts),
                first_two_producers=first.get('selected_query_actions') == 2,
                fit_query_visits=sum(item['fitted'].get('fit_query_visits', 0) for item in attempts))


class Evaluation(combined.ExternalEvaluation):
    def case(self, family, law, draw):
        portfolio = Portfolio(lifecycle.short_admission)
        builders = dict(zip(ARMS, (partial(portfolio.compare, timed=True), partial(build, portfolio, adapt=False),
                                  partial(build, portfolio, adapt=True)), strict=True))
        with (patch.multiple(previous, ARMS=ARMS, BUILDERS=builders, CONFIG=dict(previous.CONFIG, ARMS=ARMS, BUILDERS=builders)),
              patch.object(cycles, 'BACKGROUND_CONTROL', adaptive.control),
              patch.object(lifecycle, 'short_admission', portfolio.remember)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    score = ledger['scores'][phase]
                    score.update(scope(ledger, clock, row['switch'], score['active']))
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(previous, ARMS=ARMS, CONFIG=dict(previous.CONFIG, ARMS=ARMS)):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        width = self.ceiling(family, law)-self.enforced_floor(family, law)
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell.update({name: sum(score[name] for score in scores) for name in MEASUREMENTS})
            if arm == ARMS[-1] and law in REGIMES and phase in LATE:
                differences = [score['offered_value']-row['arms'][ARMS[1]]['scores'][phase]['offered_value']
                               for row, score in zip(rows, scores, strict=True)]
                cell['adaptive_lift_lower'] = paired_lower(differences, TAIL)/width
                cell['fresh_producer_lower'] = lower_event(cell['fresh_distinct_producers'], len(rows), TAIL)
                cell['initial_producer_lower'] = lower_event(cell['first_two_producers'], len(rows), TAIL)
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, disclosed.Episodes, disclosed.reference, disclosed.witness,
                   disclosed.floor, raw_return, disclosed.ceiling, memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


def validate(row, identity):
    with patch.object(previous, 'ARMS', ARMS):
        previous.validate(PANEL, row, identity)
    if not FAMILIES[identity[0]].qualified:
        return
    initial = [row['arms'][arm]['receipt']['attempts'][0]['fitted'] for arm in ARMS[1:]]
    if any(initial[0].get(key) != initial[1].get(key) for key in SHARED_EVIDENCE):
        raise ValueError('the two producer treatments must share exact initial fitting evidence')
    for arm, ledger in row['arms'].items():
        for attempt in ledger['receipt']['attempts']:
            rules, fit = attempt['rules'], attempt['fitted']
            if rules and rules[0][0][0] == adaptive.TAG:
                (_, _, alternatives, _, selectors), _ = rules[0]
                choices = {command for _, command in selectors}
                if (not fit['readout_validated'] or fit['alternate_confirmed'] < adaptive.ALTERNATE_RESETS-1
                        or not fit['readout_fit_sha256'] or len(choices) != fit['selected_query_actions']
                        or tuples(alternatives) != tuples(fit['alternate_producers']) or arm == ARMS[0]
                        or arm == ARMS[1] and len(choices) != 1):
                    raise ValueError('a producer rule must use the authenticated alternatives and assigned treatment')
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            expected = scope(ledger, clock, row['switch'], score['active'])
            if any(score[key] != value for key, value in expected.items()):
                raise ValueError('all adaptive acquisition measures must reproduce from the chronology')


def verdict(cells, memory_family):
    with patch.object(previous, 'ARMS', ARMS):
        inherited = previous.verdict(cells, memory_family)
    primary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
               if cell['qualified'] and cell['arm'] == ARMS[-1]}
    target = [primary[memory_family, law, phase] for law, phase in product(REGIMES, LATE)]
    changed = [cell for cell in target if cell['regime'] != 'stationary']
    controls = [cell for (family, law, phase), cell in primary.items()
                if family != memory_family and law in REGIMES and phase in LATE]
    lifted = [law for law in REGIMES if all(primary[memory_family, law, phase]['adaptive_lift_lower'] >= .12 for phase in LATE)]
    gates = dict(inspection_gain=all(cell['oracle_80'] and cell['risk_pass'] for cell in target),
                 identify_conditional_producers=all(cell['initial_producer_lower'] >= .80 for cell in target),
                 added_gain=len(lifted) >= 4,
                 fresh_producers=all(cell['fresh_producer_lower'] >= .65 for cell in changed),
                 preservation=all(cell['external_preservation_lower'] >= -.05 for cell in controls),
                 harm=not inherited['late_harm_misses'] and inherited['adverse_safety_pass'] == 6,
                 stationary=inherited['stationary_pass'] == 3, refusal=inherited['control_pass'] == 2)
    return dict(gates=gates, adapted_laws=lifted, inherited=inherited, passed=all(gates.values()))


def manifest():
    return dict(disclosed=disclosed.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered producer comparison changed')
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
