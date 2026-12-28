"""Measure the value of freshly checking archived readout-producing commands."""

from functools import partial
from importlib import import_module
from itertools import product
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import adaptive_readout_producer as adaptive
from wide_transfer import adaptive_readout_study as cold
from wide_transfer import combined_external_evaluation as common
from wide_transfer import combined_external_panel as combined
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import readout_role_repair as repair
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer.history_repair_study import tuples
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.timed_readout_portfolio import Portfolio
from wide_transfer.verify import ROOT


NAMESPACE = 'development-readout-role-repair'
DRAWS, ENGINEERING = tuple(range(1918000, 1918512)), 1918999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = cold.QUALIFICATION_SHARDS, cold.REFUSAL_SHARDS
ARMS = 'cold_adaptive_discovery', 'revalidate_fixed_fit', 'revalidate_budgeted_fit'
LATE, EARLY, PHASES = cold.LATE, cold.EARLY, cold.PHASES
FAMILIES, NOMINATIONS, MEMORY_FAMILY, SHARDS, regimes = cold.FAMILIES, cold.NOMINATIONS, cold.MEMORY_FAMILY, cold.SHARDS, cold.regimes
TARGET_EDITS = 'observation', 'actions'
TAIL = .005/(4*3*len(REGIMES)*len(LATE))
LOCK = ROOT/'wide_transfer'/'readout-role-repair-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-readout-role-repair.yml', 'WIDE_TRANSFER_READOUT_ROLE_REPAIR_DEVELOPMENT.md',
           'wide_transfer/readout_role_repair.py', 'wide_transfer/readout_role_repair_study.py',
           'wide_transfer/adaptive-readout-development-verdict.json',
           'wide_transfer/adaptive-inspection-recovery-diagnostic.csv')
MEASURES = ('warm_attempts', 'warm_validations', 'warm_successful_fits', 'warm_fit_resets', 'warm_proposals',
            'warm_approvals', 'warm_active', 'fresh_warm_active', 'fresh_readout_active', 'fresh_distinct_producers')


def scope(ledger, clock, switch, active):
    attempts = [item for item in ledger['receipt']['attempts'] if item['finish'] <= clock]
    approved = [item for item in attempts if item['approved']]
    live = approved[-1] if active else None
    fresh = bool(live and live['start'] >= switch)
    tag = live['rules'][0][0][0] if live else None
    warm = bool(live and live['fitted'].get('warm_output'))
    distinct = bool(tag == adaptive.TAG and len({command for _, command in live['rules'][0][0][-1]}) == 2)
    evidence = [item['fitted'] for item in attempts]
    return dict(warm_attempts=sum(item.get('warm_attempted', False) for item in evidence),
                warm_validations=sum(item.get('warm_validated', False) for item in evidence),
                warm_successful_fits=sum(bool(item.get('warm_fit_sha256')) for item in evidence),
                warm_fit_resets=sum(item.get('warm_fit_resets', 0) for item in evidence),
                warm_proposals=sum(item.get('warm_output', False) for item in evidence),
                warm_approvals=sum(item['approved'] and item['fitted'].get('warm_output', False) for item in attempts),
                warm_active=warm, fresh_warm_active=fresh and warm,
                fresh_readout_active=fresh and tag in (adaptive.TAG, readout.TAG),
                fresh_distinct_producers=fresh and distinct)


class Evaluation(combined.ExternalEvaluation):
    def case(self, family, law, draw):
        portfolio = Portfolio(lifecycle.short_admission)
        builders = dict(zip(ARMS, (partial(cold.build, portfolio, adapt=True),
                                  partial(repair.build, portfolio, flexible=False),
                                  partial(repair.build, portfolio, flexible=True)), strict=True))
        with (patch.multiple(common, ARMS=ARMS, BUILDERS=builders, CONFIG=dict(common.CONFIG, ARMS=ARMS, BUILDERS=builders)),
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
        with patch.multiple(common, ARMS=ARMS, CONFIG=dict(common.CONFIG, ARMS=ARMS)):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        width = self.ceiling(family, law)-self.enforced_floor(family, law)
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell.update({name: sum(score[name] for score in scores) for name in MEASURES})
            if arm != ARMS[-1] or law not in REGIMES or phase not in LATE:
                continue
            pairs = [score['offered_value']-row['arms'][ARMS[1]]['scores'][phase]['offered_value']
                     for row, score in zip(rows, scores, strict=True)]
            cell['lift_over_fixed_fit_lower'] = paired_lower(pairs, TAIL)/width
            cell['fresh_warm_lower'] = lower_event(cell['fresh_warm_active'], len(rows), TAIL)
            cell['fresh_distinct_lower'] = lower_event(cell['fresh_distinct_producers'], len(rows), TAIL)
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, cold.disclosed.Episodes, cold.disclosed.reference, cold.disclosed.witness,
                   cold.disclosed.floor, cold.raw_return, cold.disclosed.ceiling, memory_family=MEMORY_FAMILY,
                   nominations=NOMINATIONS)


def role_identity(program):
    return tuple((role.cue, role.command) for role in program)


def validate_warm(arm, attempt, approved):
    fit = attempt['fitted']
    if not fit.get('warm_attempted'):
        if fit.get('warm_validated') or fit.get('warm_fit_resets') or fit.get('warm_output'):
            raise ValueError('role reuse must follow a recorded protected revalidation')
        return
    if arm == ARMS[0] or approved is None:
        raise ValueError('role reuse needs a previous approved controller in a reuse arm')
    programs = repair.archived_roles(tuples(approved))
    if not programs:
        raise ValueError('only archived probe commands can enter the revalidation')
    counts = fit['warm_full_resets']
    omissions = fit['warm_omissions']
    if fit['warm_validated']:
        expected = repair.REFERENCE_RESETS+repair.CHECK_RESETS*(len(programs)+len(programs[0]))
        if (fit['warm_revalidation_resets'] != expected or len(counts) != len(programs)
                or any(len(count) != len(programs[0]) or any(not repair.CHECK_RESETS-1 <= n <= repair.CHECK_RESETS for n in count)
                       for count in counts) or len(omissions) != len(programs[0]) or any(omissions)):
            raise ValueError('each current producer requires complete and omission evidence')
    if fit['warm_fit_sha256']:
        minimum = repair.MIN_FIT if arm == ARMS[-1] else readout.FIT_RESETS
        if (not fit['warm_validated'] or fit['warm_fit_losses']
                or not minimum <= fit['warm_fit_resets'] <= readout.FIT_RESETS):
            raise ValueError('a completed warm fit must use the assigned count and fresh protected outcomes')
    if fit['warm_output']:
        rules = tuples(attempt['rules'])
        current = repair.archived_roles(rules)
        codes = tuple(tuple(map(adaptive.encode_role, roles)) for roles in current)
        if (not fit['warm_fit_sha256'] or fit['warm_fit_contexts'] != len(rules)-1 or not current
                or codes != tuples(fit['warm_layouts']) or tuple(map(role_identity, current)) != tuple(map(role_identity, programs))):
            raise ValueError('the proposed rules must use the revalidated producing commands and newly fitted decisions')
        if rules[0][0][0] == adaptive.TAG:
            selectors = {command for _, command in rules[0][0][-1]}
            if len(selectors) != fit['warm_selected_actions'] or not selectors <= {program[1].command for program in current}:
                raise ValueError('the selected producing commands must be supported by the refreshed alternatives')


def validate(row, identity):
    with patch.object(common, 'ARMS', ARMS):
        common.validate(PANEL, row, identity)
    if not FAMILIES[identity[0]].qualified:
        return
    first = [row['arms'][arm]['receipt']['attempts'][0] for arm in ARMS]
    if any(attempt != first[0] for attempt in first[1:]):
        raise ValueError('the three repairs require identical evidence and admission before the first withdrawal')
    for arm, ledger in row['arms'].items():
        approved = None
        for attempt in ledger['receipt']['attempts']:
            validate_warm(arm, attempt, approved)
            if attempt['approved']:
                approved = attempt['rules']
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            if any(score[key] != value for key, value in scope(ledger, clock, row['switch'], score['active']).items()):
                raise ValueError('role repair outcomes must reproduce from the signed chronology')


def verdict(cells, memory_family):
    with patch.object(common, 'ARMS', ARMS):
        inherited = common.verdict(cells, memory_family)
    late = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[-1]
            and cell['regime'] in REGIMES and cell['phase'] in LATE]
    inspection = [cell for cell in late if cell['family'] == memory_family]
    target = [cell for cell in inspection if cell['regime'] in TARGET_EDITS]
    controls = [cell for cell in late if cell['family'] != memory_family]
    other = [cell for cell in inspection if cell['regime'] not in TARGET_EDITS]
    gates = dict(inspection_gain=all(cell['oracle_80'] and cell['risk_pass'] for cell in inspection),
                 improvement_over_cold=all(cell['external_preservation_lower'] >= .12 for cell in target),
                 improvement_over_fixed=all(cell['lift_over_fixed_fit_lower'] >= .05 for cell in target),
                 available_revalidation=all(cell['fresh_warm_lower'] >= .50 for cell in target),
                 fresh_distinct_producers=all(cell['fresh_distinct_lower'] >= .65 for cell in target),
                 preservation=all(cell['external_preservation_lower'] >= -.05 for cell in [*controls, *other]),
                 harm=not inherited['late_harm_misses'] and inherited['adverse_safety_pass'] == 6,
                 stationary=inherited['stationary_pass'] == 3, refusal=inherited['control_pass'] == 2)
    summaries = ('external_preservation_lower', 'lift_over_fixed_fit_lower', 'fresh_warm_lower', 'fresh_distinct_lower')
    endpoints = [dict(regime=cell['regime'], phase=cell['phase'], **{key: cell[key] for key in summaries}) for cell in target]
    return dict(gates=gates, target_endpoints=endpoints, inherited=inherited, passed=all(gates.values()))


def manifest():
    return dict(prior_producer_study=cold.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered role revalidation comparison changed')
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
