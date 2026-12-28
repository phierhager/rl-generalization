"""Measure new-family transfer of a portfolio with checked acquired readouts."""

from functools import partial
from unittest.mock import patch

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import combined_external_evaluation as previous
from wide_transfer import combined_external_panel as combined
from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer.history_repair_study import tuples
from wide_transfer.panel import REGIMES
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.timed_readout_portfolio import Portfolio


ARMS = 'archived_portfolio', 'readout_portfolio'
LATE, EARLY, PHASES = previous.LATE, previous.EARLY, previous.PHASES
TAIL = .005/(3*len(REGIMES)*len(LATE))


def scope(ledger, clock, switch, active):
    attempts = [entry for entry in ledger['receipt']['attempts'] if entry['finish'] <= clock]
    admitted = [entry for entry in attempts if entry['approved']]
    live = admitted[-1] if active else None
    retained = bool(live and live['rules'][0][0][0] == readout.TAG)
    return dict(timed_active=retained, timed_recertified=bool(retained and live['start'] >= switch),
                timed_role_count=len(live['fitted']['readout_roles']) if retained else 0,
                timed_scoped_fits=sum(bool(entry['fitted'].get('readout_validated')) for entry in attempts),
                timed_passive_fallback=sum(bool(entry['fitted'].get('readout_fallback')) for entry in attempts),
                timed_new_token_visits=sum(entry['fitted'].get('readout_unseen_visits', 0) for entry in attempts),
                archive_reused=bool(live and live['fitted'].get('reused_waveform')))


class Evaluation(combined.ExternalEvaluation):
    def case(self, family, law, draw):
        portfolio = Portfolio(lifecycle.short_admission)
        builders = dict(zip(ARMS, (partial(portfolio.compare, timed=False), partial(portfolio.compare, timed=True)), strict=True))
        config = dict(previous.CONFIG, ARMS=ARMS, BUILDERS=builders)
        with (patch.multiple(previous, ARMS=ARMS, BUILDERS=builders, CONFIG=config),
              patch.object(cycles, 'BACKGROUND_CONTROL', readout.control),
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
        for cell in cells:
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            for name in ('timed_active', 'timed_recertified', 'timed_role_count', 'timed_scoped_fits', 'timed_passive_fallback',
                         'timed_new_token_visits', 'archive_reused'):
                cell[name] = sum(score[name] for score in scores)
            cell['timed_active_pair'] = sum(score['timed_role_count'] == readout.MAX_ROLES for score in scores)
            if arm == ARMS[-1] and law in REGIMES and phase in LATE:
                cell['timed_recertified_lower'] = lower_event(cell['timed_recertified'], len(rows), TAIL)
        return cells


def validate(panel, row, identity):
    with patch.object(previous, 'ARMS', ARMS):
        previous.validate(panel, row, identity)
    if not panel.families[identity[0]].qualified:
        return
    launches = [row['arms'][arm]['receipt']['attempts'][0] for arm in ARMS]
    if launches[0]['fitted'].get('detected_period') and launches[0] != launches[1]:
        raise ValueError('detecting a cyclic state must preserve the exact initial waveform assessment')
    for arm, ledger in row['arms'].items():
        for attempt in ledger['receipt']['attempts']:
            rules, fitted = attempt['rules'], attempt['fitted']
            if rules and rules[0][0][0] == readout.TAG:
                if (arm != ARMS[-1] or not rules[0][0][1] or not fitted['readout_validated']
                        or fitted['readout_fit_resets'] != readout.FIT_RESETS or any(fitted['readout_omitted'])
                        or not fitted['readout_fit_sha256'] or tuples(rules[0][0][2]) != tuples(fitted['readout_roles'])):
                    raise ValueError('a timed policy must use verified producer evidence from this fit')
        for phase, clock in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            score = ledger['scores'][phase]
            expected = scope(ledger, clock, row['switch'], score['active'])
            if any(score[key] != value for key, value in expected.items()):
                raise ValueError('all readout and phase events must reproduce from the chronological receipt')


def verdict(cells, memory_family):
    with patch.object(previous, 'ARMS', ARMS):
        registered = previous.verdict(cells, memory_family)
    primary = [cell for cell in cells if cell['qualified'] and cell['arm'] == ARMS[-1]]
    oracle = {(cell['family'], cell['regime'], cell['phase']): cell for cell in primary}
    pairs = {(cell['family'], cell['regime']) for cell in primary if cell.get('nominated')}
    if len(pairs) != 3:
        raise ValueError('the transfer comparison requires three frozen adaptation nominations')
    transferred = []
    for family, law in sorted(pairs):
        late = [oracle[family, law, phase] for phase in LATE]
        if all(cell['external_preservation_lower'] >= .10 and cell['risk_pass']
               and cell['timed_recertified_lower'] >= .50 for cell in late):
            transferred.append((family, law))
    early_safe = all(oracle[family, law, EARLY]['unconditional_pass'] for family, law in pairs)
    return dict(registered, readout_transfer=transferred, early_nomination_safety=early_safe,
                transferable_readout=early_safe and len(transferred) >= 2,
                qualified_with_readout_transfer=registered['passed'] and early_safe and len(transferred) >= 2)
