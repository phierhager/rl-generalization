"""Test whether pooled readings and learned alignment improve protected decisions."""

from functools import partial
from importlib import import_module
from math import isfinite
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import acquired_event_study as events, budget_clock_watch as watch
from wide_transfer import combined_external_evaluation as common, observable_cycle_feedback as cycles
from wide_transfer import contextual_readout_contrasts as pooled, contextual_readout_proposals as proposals
from wide_transfer import persistent_event_external_study as runner, readout_history_development as previous
from wide_transfer import receipt_rule_normalization as audit, recurrent_failure_budget_development as lifecycle
from wide_transfer.history_repair_study import tuples
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.timed_readout_portfolio import Portfolio
from wide_transfer.verify import ROOT


NAMESPACE = 'disclosed-pooled-and-aligned-readouts'
DRAWS, ENGINEERING = tuple(range(1926000, 1926512)), 1926999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 24, 4
ARMS = (*proposals.MODES, 'selected')
FAMILIES, NOMINATIONS, MEMORY_FAMILY = previous.FAMILIES, previous.NOMINATIONS, previous.MEMORY_FAMILY
regimes, SHARDS = previous.regimes, previous.SHARDS
REGISTERED_BEST = {previous.disclosed.NATIVE: 'pooled', previous.disclosed.CONTINUOUS: 'aligned', MEMORY_FAMILY: 'ordered'}
LIFT = {'pooled': 'latest', 'aligned': 'pooled', 'selected': None}
TAIL = .005 / (len(LIFT) * len(NOMINATIONS) * len(REGIMES) * len(common.LATE))
LOCK = ROOT / 'wide_transfer' / 'contextual-readout-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-contextual-readout-development.yml',
           'WIDE_TRANSFER_CONTEXTUAL_READOUT_DEVELOPMENT.md', 'wide_transfer/contextual_readout_development.py',
           'wide_transfer/contextual_readout_proposals.py', 'wide_transfer/contextual_readout_contrasts.py',
           'wide_transfer/receipt_rule_normalization.py', 'wide_transfer/readout-history-development-panel-verdict.json')
SHARED = (*previous.SHARED, 'history_survey_sha256', 'history_markers')
TAGS = (previous.history.TAG, pooled.TAG)


def stages(ledger, family, clock, switch, active):
    scope = previous.stages(ledger, family, clock, switch, active)
    completed = [entry for entry in ledger['receipt']['attempts'] if entry['finish'] <= clock]
    live = next((entry for entry in reversed(completed) if entry['approved']), None) if active else None
    mode = live['rules'][0][0][1] if live and live['rules'][0][0][0] in TAGS else ''
    return dict(scope, learned_history=bool(mode), fresh_history=bool(mode and live['start'] >= switch),
                live_summary=mode, initial_recodings=completed[0]['fitted'].get('history_recodings', 0) if completed else 0)


class Evaluation(common.Evaluation):
    def case(self, family, law, draw):
        portfolio = Portfolio(lifecycle.short_admission)
        builders = {arm: partial(proposals.build, portfolio, mode=arm) for arm in ARMS}
        config = dict(common.CONFIG, ARMS=ARMS, BUILDERS=builders)
        with (patch.multiple(common, ARMS=ARMS, BUILDERS=builders, CONFIG=config),
              patch.object(events, 'run', watch.run), patch.object(cycles, 'BACKGROUND_CONTROL', proposals.control),
              patch.object(lifecycle, 'short_admission', portfolio.remember)):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            for ledger in row['arms'].values():
                for phase, clock in zip(common.PHASES, (*row['clocks'], row['early_clock']), strict=True):
                    score = ledger['scores'][phase]
                    score.update(stages(ledger, family, clock, row['switch'], score['active']))
        return row

    def aggregate(self, family, law, rows):
        with (patch.object(common, 'ARMS', ARMS), patch.object(common.cyclic, 'FAMILIES', self.families),
              patch.multiple(events, floor=self.enforced_floor, ceiling=self.ceiling)):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        width = self.ceiling(family, law) - self.enforced_floor(family, law)
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell['scoped'] = sum(score['full_initial_scope'] for score in scores)
            cell['readout_fresh'] = sum(score['fresh_history'] for score in scores)
            cell['recoded'] = sum(bool(score['initial_recodings']) for score in scores)
            for mode in proposals.MODES:
                cell[f'live_{mode}'] = sum(score['live_summary'] == mode for score in scores)
            if arm in LIFT and law in REGIMES and phase in common.LATE:
                baseline = LIFT[arm] or REGISTERED_BEST[family]
                paired = [score['offered_value'] - row['arms'][baseline]['scores'][phase]['offered_value']
                          for row, score in zip(rows, scores, strict=True)]
                cell['comparison_arm'] = baseline
                cell['comparison_gain_lower'] = paired_lower(paired, TAIL) / width
        return cells


adapter = previous.disclosed
PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, adapter.Episodes, adapter.reference, adapter.witness,
                   adapter.floor, adapter.raw_return, adapter.ceiling, memory_family=MEMORY_FAMILY,
                   nominations=NOMINATIONS)


def validate(row, identity):
    with (patch.object(common, 'ARMS', ARMS), patch.object(common.original, 'verify_receipt', watch.verify_receipt)):
        audit.verify(common.validate, PANEL, row, identity)
    family = identity[0]
    if not FAMILIES[family].qualified:
        return
    initial = [row['arms'][arm]['receipt']['attempts'][0]['fitted'] for arm in ARMS]
    if any(tuple(item.get(key) for key in SHARED) != tuple(initial[0].get(key) for key in SHARED) for item in initial[1:]):
        raise ValueError('all representations must share the original randomized public history')
    for arm, ledger in row['arms'].items():
        if not ledger['receipt']['charged_watch']:
            raise ValueError('the original charged-clock watch must observe every admitted policy')
        for phase, clock in zip(common.PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            if any(score[key] != value for key, value in stages(ledger, family, clock, row['switch'], score['active']).items()):
                raise ValueError('active representation and scope must match the signed chronology')
        for attempt in ledger['receipt']['attempts']:
            check_summary(arm, attempt['rules'], attempt['fitted'])


def check_summary(arm, rules, fit):
    recorded = fit.get('history_selected_mode')
    if recorded:
        scores = fit['history_cross_validation']
        if arm == 'selected':
            vocabulary = tuple(mode for mode, _ in scores)
            if (vocabulary != proposals.CANDIDATES or any(not isfinite(error) or error < 0 for _, error in scores)
                    or min(scores, key=lambda entry: entry[1])[0] != recorded):
                raise ValueError('the selected summary must be the fixed minimum of checked treatment-prediction errors')
        elif recorded != arm or scores:
            raise ValueError('the matched representation arm must use its assigned history summary')
    if not rules or rules[0][0][0] not in TAGS:
        return
    tag, mode, codes, _, *detail = rules[0][0]
    if (not recorded or recorded != mode or not fit['readout_validated'] or not fit['history_fit_sha256']
            or tuples(codes) != tuples(fit['readout_roles']) or (tag == pooled.TAG) != (mode in pooled.MODES)):
        raise ValueError('a readout policy requires the fitted representation and checked command scopes')
    if tag == pooled.TAG:
        markers, recoding, _ = detail
        if (tuples(markers) != tuples(fit['history_markers']) or len(recoding) != 2 * fit['history_recodings']
                or (mode == 'pooled' and recoding)):
            raise ValueError('visible recoding must match the checked public marker vocabulary')


def verdict(cells, memory_family):
    with patch.object(common, 'ARMS', ARMS):
        summary = common.verdict(cells, memory_family)
    ordinary = {(row['family'], row['regime'], row['arm'], row['phase']): row for row in cells
                if row['qualified'] and row['regime'] in REGIMES and row['phase'] in common.LATE}

    def reaches(family, law, arm, bound):
        return all(ordinary[family, law, arm, phase]['comparison_gain_lower'] >= bound for phase in common.LATE)

    native, fluid = previous.disclosed.NATIVE, previous.disclosed.CONTINUOUS
    pooling = [law for law in REGIMES if reaches(native, law, 'pooled', .05)]
    aligning = [law for law in REGIMES if reaches(fluid, law, 'aligned', .08)]
    preservation = [family for family in NOMINATIONS if reaches(family, 'stationary', 'selected', -.05)]
    joint_families = [(family, law) for family in NOMINATIONS for law in REGIMES
                      if all(ordinary[family, law, 'selected', phase]['oracle_80']
                             and ordinary[family, law, 'selected', phase]['risk_pass'] for phase in common.LATE)]
    harm = [key for key, row in ordinary.items() if not row['risk_pass']]
    adverse = [row for row in cells if row['qualified'] and row['regime'] not in REGIMES
               and row['phase'] in common.LATE]
    gates = dict(pooling='stationary' in pooling and len(pooling) >= 2,
                 alignment={'stationary', NOMINATIONS[fluid]}.issubset(aligning),
                 stationary_selection=len(preservation) == len(NOMINATIONS),
                 selected_gain=len({family for family, _ in joint_families}) >= 2,
                 safety=not harm and all(row['unconditional_pass'] for row in adverse),
                 refusal=summary['control_pass'] == 2, stationary_alarms=summary['stationary_pass'] == 3)
    return dict(gates=gates, pooled_lift=pooling, aligned_lift=aligning, preserved_stationary=preservation,
                selected_joint_80=joint_families, ordinary_harm_misses=harm, inherited=summary, passed=all(gates.values()))


def manifest():
    return dict(previous=previous.lock(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered pooled and aligned readout comparison changed')
    return file_hash(LOCK)


def evaluate(identity, registration):
    design = import_module(registration)
    row = design.PANEL.case(*identity)
    design.validate(row, identity)
    return row


SETTINGS = dict(NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, QUALIFICATION_SHARDS=QUALIFICATION_SHARDS,
                REFUSAL_SHARDS=REFUSAL_SHARDS, ARMS=ARMS, verdict=verdict, evaluate=evaluate)


def matrix(registration):
    with patch.multiple(runner, **SETTINGS):
        return runner.matrix(registration)


if __name__ == '__main__':
    with patch.multiple(runner, **SETTINGS):
        runner.main()
