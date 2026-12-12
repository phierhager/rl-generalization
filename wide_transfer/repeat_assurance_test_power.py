"""Measure how much protected evidence an absolute lease claim could require."""

import argparse
from itertools import product
from math import ceil, expm1, log, log1p
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import repeat_assurance_panel as study
from wide_transfer.challenge_lease_bound import design
from wide_transfer.guarded_transfer import OPERATIONAL


PANEL_LAWS = ('dynamics', 'aliased', 'misdirected')
LEASES = (100, 200, 380)
COMMON_CAPS = (0., .0001, .001, 1.)
TAIL, SAFETY = .0125, .05
ISOLATED = ((0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))


def weights(rates):
    control, response = rates
    return tuple((control if a else 1. - control) * (response if b else 1. - response)
                 for a, b in product((False, True), repeat=2))


def report(output):
    rows = []
    for family, task in study.FAMILIES.items():
        if not task.qualified:
            continue
        for law in PANEL_LAWS:
            world = study.Episodes(family, law, 0, f'assay-power:{family}:{law}')
            try:
                modes = []
                for mode in world.assay_modes:
                    world.set_assay_mode(mode)
                    modes.append(weights(world.pressure_rates()))
            finally:
                world.close()
            menus = (('advertised', modes[:2]), ('whole_menu', modes), ('isolated_strata', (modes[0], *ISOLATED)))
            for lease, common_cap, (name, tested) in product(LEASES, COMMON_CAPS, menus):
                raw_cap = -expm1(log1p(-SAFETY / OPERATIONAL) / lease)
                optimal = design(modes[0], tested, raw_cap, tail=TAIL, stratum_upper=(common_cap, 1., 1., 1.))
                if name == 'isolated_strata' and common_cap == 0.:
                    analytic = ceil(log(TAIL) / log1p(-raw_cap / sum(modes[0][1:])))
                    if optimal.required_trials != analytic:
                        raise ValueError('a fully exposed rare stratum did not reproduce the analytic sample count')
                rows.append(dict(family=family, law=law, service_episodes=lease, menu=name,
                                 common_stratum_harm_cap=common_cap, target_raw_risk=raw_cap,
                                 worst_unsafe_probe_risk=optimal.worst_case_test_risk,
                                 zero_loss_resets_required=optimal.required_trials,
                                 reset_probabilities=optimal.probabilities))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    report(parser.parse_args().output)
