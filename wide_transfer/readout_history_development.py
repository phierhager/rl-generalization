"""Separate supported query breadth from the memory used at commitment."""

from functools import partial
from importlib import import_module
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import acquired_event_study as events
from wide_transfer import budget_clock_watch as watch
from wide_transfer import combined_external_evaluation as common
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import readout_boundary_panel as disclosed
from wide_transfer import readout_history_contrasts as history
from wide_transfer import readout_history_proposals as proposals
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import repeated_readout_evidence as repeated
from wide_transfer import repeated_readout_study as old
from wide_transfer.panel import REGIMES
from wide_transfer.readout_boundary_tasks import QUERY
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.timed_readout_portfolio import Portfolio
from wide_transfer.verify import ROOT


NAMESPACE = 'disclosed-readout-scope-and-history'
DRAWS, ENGINEERING = tuple(range(1924000, 1924512)), 1924999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 24, 4
ARMS = ('frozen_readouts', 'two_role_latest', 'expanded_latest', 'expanded_counts', 'expanded_ordered')
MODES = dict(zip(ARMS[1:], ('latest', *history.MODES), strict=True))
FAMILIES, NOMINATIONS, MEMORY_FAMILY = disclosed.FAMILIES, disclosed.NOMINATIONS, disclosed.MEMORY_FAMILY
regimes = disclosed.regimes
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
TAIL = .005/(6*3*len(REGIMES)*len(common.LATE))
LOCK = ROOT/'wide_transfer'/'readout-history-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-readout-history-development.yml',
           'WIDE_TRANSFER_READOUT_HISTORY_DEVELOPMENT.md', 'wide_transfer/readout_history_development.py',
           'wide_transfer/readout_history_proposals.py', 'wide_transfer/readout_history_contrasts.py',
           'wide_transfer/readout-boundary-panel-verdict.json',
           'wide_transfer/readout-boundary-scope-diagnostic.csv')
SHARED = ('readout_roles', 'readout_cues', 'readout_validated', 'readout_ordinary', 'readout_omitted',
          'history_fit_sha256', 'history_visits', 'learned_history_cues')


def stages(ledger, family, clock, switch, active):
    attempts = [entry for entry in ledger['receipt']['attempts'] if entry['finish'] <= clock]
    if not attempts:
        return dict(full_initial_scope=False, learned_history=False, fresh_history=False)
    roles = attempts[0]['fitted'].get('readout_roles', ())
    required = 4 if family == disclosed.NATIVE else 3
    coverage = {cue-QUERY for cue, *_ in roles if QUERY <= cue < QUERY+required}
    live = next((entry for entry in reversed(attempts) if entry['approved']), None) if active else None
    learned = bool(live and live['rules'][0][0][0] == history.TAG)
    return dict(full_initial_scope=len(coverage) == required and bool(attempts[0]['fitted'].get('readout_validated')),
                learned_history=learned, fresh_history=learned and live['start'] >= switch)


class Evaluation(common.Evaluation):
    def case(self, family, law, draw):
        portfolio = Portfolio(lifecycle.short_admission)
        builders = {ARMS[0]: partial(repeated.build, portfolio, aggregate=True),
                    ARMS[1]: partial(proposals.build, portfolio, mode='latest', role_limit=2)}
        builders.update({arm: partial(proposals.build, portfolio, mode=MODES[arm]) for arm in ARMS[2:]})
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
        with (patch.multiple(common, ARMS=ARMS, CONFIG=dict(common.CONFIG, ARMS=ARMS)),
              patch.object(common.cyclic, 'FAMILIES', self.families),
              patch.multiple(events, floor=self.enforced_floor, ceiling=self.ceiling)):
            cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return cells
        width = self.ceiling(family, law)-self.enforced_floor(family, law)
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            for name in ('full_initial_scope', 'learned_history', 'fresh_history'):
                cell[name] = sum(score[name] for score in scores)
                cell[name+'_lower'] = lower_event(cell[name], len(scores), TAIL)
            if arm != ARMS[0] and law in REGIMES and phase in common.LATE:
                previous = ARMS[ARMS.index(arm)-1]
                paired = [score['offered_value']-row['arms'][previous]['scores'][phase]['offered_value']
                          for score, row in zip(scores, rows, strict=True)]
                cell['adjacent_lift_lower'] = paired_lower(paired, TAIL)/width
        return cells


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, disclosed.Episodes, disclosed.reference, disclosed.witness,
                   disclosed.floor, disclosed.raw_return, disclosed.ceiling, memory_family=MEMORY_FAMILY,
                   nominations=NOMINATIONS)


def validate(row, identity):
    with (patch.object(common, 'ARMS', ARMS), patch.object(common.original, 'verify_receipt', watch.verify_receipt)):
        common.validate(PANEL, row, identity)
    family = identity[0]
    if not FAMILIES[family].qualified:
        return
    initial = [row['arms'][arm]['receipt']['attempts'][0]['fitted'] for arm in ARMS[1:]]
    if any(item.get('history_survey_sha256') != initial[0].get('history_survey_sha256') for item in initial[1:]):
        raise ValueError('learned query breadth must use the same initial randomized survey in all new arms')
    if any(tuple(item.get(key) for key in SHARED) != tuple(initial[1].get(key) for key in SHARED) for item in initial[2:]):
        raise ValueError('expanded readout summaries must share exactly the first randomized evidence')
    for arm, ledger in row['arms'].items():
        if not ledger['receipt']['charged_watch']:
            raise ValueError('every arm must use the same charged-clock monitor')
        for phase, clock in zip(common.PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            if any(score[key] != value for key, value in stages(ledger, family, clock, row['switch'], score['active']).items()):
                raise ValueError('development stages must reproduce from the signed chronology')
        for attempt in ledger['receipt']['attempts']:
            rules, fit = attempt['rules'], attempt['fitted']
            if rules and rules[0][0][0] == history.TAG:
                _tag, mode, codes, _passive, _coefficients = rules[0][0]
                if (arm == ARMS[0] or mode != MODES[arm] or not fit['readout_validated']
                        or old.tuples(codes) != old.tuples(fit['readout_roles']) or not fit['history_fit_sha256']):
                    raise ValueError('a history policy must use the checked acquired contexts and its own assigned summary')


def verdict(cells, memory_family):
    with patch.object(common, 'ARMS', ARMS):
        inherited = common.verdict(cells, memory_family)
    late = {(cell['family'], cell['regime'], cell['arm'], cell['phase']): cell for cell in cells
            if cell['qualified'] and cell['regime'] in REGIMES and cell['phase'] in common.LATE}
    families = tuple(NOMINATIONS)
    stationarity = [late[family, 'stationary', ARMS[-1], 'final'] for family in families]
    breadth = [(family, law) for family in families for law in REGIMES
               if all(late[family, law, ARMS[2], phase]['adjacent_lift_lower'] >= .08 for phase in common.LATE)]
    ordering = [law for law in REGIMES if all(late[memory_family, law, ARMS[-1], phase]['adjacent_lift_lower'] >= .10
                                            for phase in common.LATE)]
    gates = dict(scoped_acquisition=all(cell['full_initial_scope_lower'] >= .75 for cell in stationarity),
                 breadth_lift=len({family for family, _ in breadth}) >= 2,
                 order_lift='stationary' in ordering and len(ordering) >= 3,
                 late_gain=inherited['joint_80'] >= 3,
                 safety=not inherited['late_harm_misses'] and inherited['adverse_safety_pass'] == 6,
                 refusal=inherited['control_pass'] == 2, stationary_alarms=inherited['stationary_pass'] == 3)
    return dict(gates=gates, breadth_lift=breadth, ordering_lift=ordering, inherited=inherited, passed=all(gates.values()))


def manifest():
    return dict(disclosed=disclosed.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered query breadth and history comparison changed')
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
