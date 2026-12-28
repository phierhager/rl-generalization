"""Passively record recent ordinary operating returns to diagnose prospective search triggers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_checked_state_scope_transfer_external as state_panel
from wide_transfer import live_checked_representation_external as support_panel
from wide_transfer import live_checked_state_scope_runner as state
from wide_transfer import live_checked_representation_local_guard_development as learner

LAWS = 'stationary', 'dynamics', 'objective', 'actions', 'observation'
FAMILIES = {family: state_panel for family in state_panel.NOMINATIONS}
FAMILIES.update({'stochastic_photon_counter_dead_time': support_panel, 'irreversible_sorbent_column_packing': support_panel})
NAMESPACE = 'development-ordinary-return-search-trigger'
CHECKS, TARGET = 3, .8
RESERVE, DRAWS = 2322529, range(2322530, 2322538)
spacing = learner.live.boundary.spacing
BASE_MONITOR = spacing.monitor


def tracking(batch, events):
    base = BASE_MONITOR(batch)

    def factory(frame, roles):
        parent = base(frame, roles)

        class Renewal(parent):
            def watch_type(self, watch):
                inherited, renewal = super().watch_type(watch), self

                class Watch(inherited):
                    def alarm(self, candidate, baseline):
                        events.append((renewal.world.spent, candidate, baseline))
                        return super().alarm(candidate, baseline)

                return Watch

        return Renewal

    return factory


def collect(design, identity):
    with patch.object(state, 'NAMESPACE', NAMESPACE):
        return state.collect(design, identity, state.PRIMARY)


def evaluate(identity):
    family, law, draw = identity
    panel, events = FAMILIES[family], []
    with patch.object(spacing, 'monitor', lambda batch: tracking(batch, events)):
        header, trace = collect(panel, identity)
    if draw == RESERVE:
        assert (header, trace) == collect(panel, identity), 'adding telemetry must preserve the exact live trace'
    if trace['paid_loss'] or trace['scope_failure']:
        raise ValueError('the observed service must respect its original envelope')
    early, final = (header['clocks'][name] for name in ('early', 'final'))
    floor = panel.FAMILIES[family].baseline
    approvals = [trial['finish'] for trial in trace['trials'] if trial['approval'] and trial['finish'] <= final]
    admission = max(approvals, default=final + 1)
    recent = [(value, retreat) for at, value, retreat in events if admission <= at <= early]
    pressured = [payout for start, finish, _, _, payout, _, valid in trace['sequence_renewals']
                 if admission <= start <= finish <= early and valid]
    score = trace['scores']['final']
    target = score['gain']/score['share'] if score['active'] and score['share'] else None
    ordinary = mean(value - retreat for value, retreat in recent[-CHECKS:]) / (1.-floor) if len(recent) >= CHECKS else None
    pressure = (mean(pressured[-CHECKS:])-floor) / (1.-floor) if len(pressured) >= CHECKS else None
    return dict(family=family, law=law, draw=draw, final_gain=score['gain'],
                final_stage=freshness.stages(header, trace, floor, 'final'),
                retained=score['active'] and admission <= early, target=target,
                below_target=target is not None and target < TARGET,
                operating_pairs=len(events), recent_ordinary=len(recent), recent_pressure=len(pressured),
                ordinary=ordinary, pressure=pressure, ordinary_flag=ordinary is not None and ordinary < TARGET,
                pressure_flag=pressure is not None and pressure < TARGET,
                fresh_ordinary=sum(header['switch'] <= at <= early for at, _, _ in events),
                raw_loss=trace['any_raw_loss'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--reserve', action='store_true')
    options = cli.parse_args()
    cases = product(FAMILIES, ('objective',) if options.reserve else LAWS, (RESERVE,) if options.reserve else DRAWS)
    with ProcessPoolExecutor(max_workers=6) as pool:
        write_csv(options.output, list(pool.map(evaluate, cases)))
