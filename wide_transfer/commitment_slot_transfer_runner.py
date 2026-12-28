"""Compare complete-program discovery with the prior protected portfolio."""

from functools import partial
from importlib import import_module
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import joint_reply_transfer_runner as previous
from wide_transfer import public_commitment_slot_service as live


REFERENCE, SHORT, PRIMARY = ARMS = live.ARMS
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2250000, 2250512)), 2249999
NAMESPACE = 'held-out-protected-complete-slot-replay'
harness = previous.harness


def compare(design, identity, namespace=NAMESPACE):
    shared, arms = None, {}
    for arm in ARMS:
        header = live.run(design, identity, arm, namespace)
        arms[arm], = header.pop('arms').values()
        if shared is not None and header != shared:
            raise ValueError('the complete-program comparisons must use matched worlds and clocks')
        shared = header
    return dict(shared, arms=arms)


def cell(design, rows, arm):
    statistic = previous.statistic
    with patch.multiple(statistic, ARMS=ARMS, REFERENCE=REFERENCE, COLD=SHORT, WARM=PRIMARY, PRIMARY=PRIMARY):
        result = statistic.cell(design, rows, arm)
    if result['family'] == design.REFUSAL:
        return result
    stages = [row['arms'][arm]['complete_slot_replay'] for row in rows]
    result.update(slot_timing_draws=sum(bool(s['timing_supported']) for s in stages),
                  slot_clock_declines=sum(bool(s['clock_declines']) for s in stages),
                  slot_nomination_draws=sum(bool(s['nominations']) for s in stages),
                  slot_archive_draws=sum(bool(s['archive_rechecks']) for s in stages),
                  mean_slot_charge=mean(s['route_charge'] for s in stages),
                  slot_final_active=sum(live.routes.active_route(row, arm, 'final') == live.TAG for row in rows))
    for measure in ('early', 'sampled', 'final', 'cumulative'):
        result[f'{measure}_lift_vs_full_fit'] = statistic.lift(rows, arm, PRIMARY, measure)
    return result


def verdict(design, cells):
    renamed = [dict(c, pattern_final_active=c.get('slot_final_active')) for c in cells]
    with patch.multiple(previous, ARMS=ARMS, REFERENCE=REFERENCE, SHORT=SHORT, PRIMARY=PRIMARY):
        summary = previous.verdict(design, renamed)
    summary['gates']['slot_transfer'] = summary['gates'].pop('pattern_transfer')
    return summary


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(cell, design), verdict=partial(verdict, design))


def evaluate_case(design_name, identity):
    return compare(import_module(design_name), identity)


if __name__ == '__main__':
    with patch.multiple(previous, registration=registration, __doc__=__doc__):
        previous.main()
