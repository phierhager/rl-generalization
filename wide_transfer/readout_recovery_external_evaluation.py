"""Compare validated readout repair and charged-clock monitoring on later families."""

from functools import partial
from unittest.mock import patch

from wide_transfer import acquired_event_study as events
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import adaptive_readout_producer as adaptive
from wide_transfer import budget_clock_watch as clock_watch
from wide_transfer import combined_external_evaluation as common
from wide_transfer import combined_external_panel as combined
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import readout_role_repair as repair
from wide_transfer import readout_role_repair_study as development
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer.history_repair_study import tuples
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.timed_readout_portfolio import Portfolio


ARMS = 'timed_readout', 'revalidated_readout', 'clock_monitored_readout'
LATE, EARLY, PHASES = common.LATE, common.EARLY, common.PHASES
TAIL = .005/(3*len(REGIMES)*len(PHASES)*3)
BASE_RUN = events.run


def run(world, reference, seed, floor, score, arm, **kwargs):
    operate = clock_watch.run if arm == ARMS[-1] else BASE_RUN
    return operate(world, reference, seed, floor, score, arm, **kwargs)


def scope(ledger, clock, switch, active):
    counts = development.scope(ledger, clock, switch, active)
    first = next((time for time, _ in ledger['receipt']['alarms'] if switch <= time <= clock), None)
    return dict(counts, detected_edit=first is not None, observed_detection_charge=first-switch if first is not None else 0)


class Evaluation(combined.ExternalEvaluation):
    def case(self, family, law, draw):
        portfolio = Portfolio(lifecycle.short_admission)
        warm = partial(repair.build, portfolio, flexible=True)
        builders = dict(zip(ARMS, (partial(portfolio.compare, timed=True), warm, warm), strict=True))
        config = dict(common.CONFIG, ARMS=ARMS, BUILDERS=builders)
        with (patch.multiple(common, ARMS=ARMS, BUILDERS=builders, CONFIG=config),
              patch.object(events, 'run', run),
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
            fields = (*development.MEASURES, 'detected_edit', 'observed_detection_charge')
            cell.update({name: sum(score[name] for score in scores) for name in fields})
            if arm != ARMS[-1] or law not in REGIMES:
                continue
            for other in ARMS[:-1]:
                diffs = [score['offered_value']-row['arms'][other]['scores'][phase]['offered_value']
                         for row, score in zip(rows, scores, strict=True)]
                cell[f'lift_{other}_lower'] = paired_lower(diffs, TAIL)/width
            cell['fresh_readout_lower'] = lower_event(cell['fresh_readout_active'], len(scores), TAIL)
        return cells


def validate_cold(arm, rules, fit):
    if not rules:
        return
    tag = rules[0][0][0]
    if tag not in (adaptive.TAG, readout.TAG):
        return
    if (not fit.get('readout_validated') or any(fit['readout_omitted'])
            or fit['readout_fit_resets'] != readout.FIT_RESETS or not fit['readout_fit_sha256']):
        raise ValueError('cold readout proposals must use their current checked fitting evidence')
    header = rules[0][0]
    if tag == readout.TAG and (not header[1] or tuples(header[2]) != tuples(fit['readout_roles'])):
        raise ValueError('timed readouts must use the learned and validated roles')
    if tag == adaptive.TAG:
        if (arm == ARMS[0] or fit['alternate_confirmed'] < adaptive.ALTERNATE_RESETS-1
                or tuples(header[2]) != tuples(fit['alternate_producers'])
                or len({command for _, command in header[-1]}) != fit['selected_query_actions']):
            raise ValueError('adaptive producers need current authenticated alternatives')


def validate(panel, row, identity):
    with (patch.object(common, 'ARMS', ARMS),
          patch.object(common.original, 'verify_receipt', clock_watch.verify_receipt)):
        common.validate(panel, row, identity)
    if not panel.families[identity[0]].qualified:
        return
    first = [row['arms'][arm]['receipt']['attempts'][0] for arm in ARMS[1:]]
    if first[0] != first[1]:
        raise ValueError('the monitoring comparison must preserve initial training and admission exactly')
    for arm, ledger in row['arms'].items():
        receipt = ledger['receipt']
        if bool(receipt.get('charged_watch')) != (arm == ARMS[-1]):
            raise ValueError('the charged-clock monitor must be assigned before the draw')
        previous = None
        for attempt in receipt['attempts']:
            development.validate_warm(development.ARMS[0 if arm == ARMS[0] else -1], attempt, previous)
            if not attempt['fitted'].get('warm_output'):
                validate_cold(arm, attempt['rules'], attempt['fitted'])
            if attempt['approved']:
                previous = attempt['rules']
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            if any(score[name] != value for name, value in scope(ledger, clock, row['switch'], score['active']).items()):
                raise ValueError('monitored adaptation must reproduce from the signed chronology')


def verdict(cells, memory_family):
    with patch.object(common, 'ARMS', ARMS):
        inherited = common.verdict(cells, memory_family)
    primary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
               if cell['qualified'] and cell['arm'] == ARMS[-1]}
    nominated = sorted({(family, law) for (family, law, _), cell in primary.items() if cell.get('nominated')})
    if len(nominated) != 3:
        raise ValueError('external recovery requires three different adaptation nominations')
    preserved = [pair for pair in nominated if all(primary[*pair, clock]['fresh_readout_lower'] >= .50
                 and primary[*pair, clock]['risk_pass'] for clock in LATE)]
    early = [pair for pair in nominated if primary[*pair, EARLY]['lift_revalidated_readout_lower'] >= .05
             and primary[*pair, EARLY]['unconditional_pass']]
    early_safe = all(primary[*pair, EARLY]['unconditional_pass'] for pair in nominated)
    gate = dict(readout_recovery=len(preserved) >= 2, clock_recovery_lift=len(early) >= 2,
                early_nomination_safety=early_safe, inherited_qualification=inherited['passed'])
    return dict(inherited, gates=gate, fresh_readout_nominations=preserved, early_monitor_lift_nominations=early,
                qualified_recovery=all(gate.values()))
