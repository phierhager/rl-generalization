"""Compare passive and interventional evidence at the same protected proposal slot."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_reward_contrast_live_development as directional
from wide_transfer import structural_reply_recovery_external as disclosed


REFERENCE, ACTIVE, PRIMARY = ARMS = 'passive_delay_evidence', 'protected_delay_excitation', 'protected_directional_returns'
SHORT_UNIFORM, SHORT_DIRECTIONAL = 'protected_short_uniform_returns', 'protected_short_directional_returns'
NAMESPACE = 'disclosed-protected-delay-admission'
study, live, excitation = disclosed.study, disclosed.study.delayed, directional.excitation
PANELS = {**live.feedback.PANELS, **dict.fromkeys(disclosed.FAMILIES, disclosed)}


def run(design, identity, arm, namespace=NAMESPACE):
    delay = live.delay_counts()
    excitation_counts = dict(scouts=0, supported=0, scout_charge=0)
    ratios = []
    probes = partial(excitation.reconsider, excitation=excitation_counts)
    return_fit = {PRIMARY: directional.STAGED, SHORT_UNIFORM: directional.UNIFORM, SHORT_DIRECTIONAL: directional.PRIMARY}
    fitted = partial(directional.reconsider, nominate=partial(directional.nominate, arm=return_fit.get(arm),
                                                              amounts=ratios), repair=None)
    proposal = {REFERENCE: excitation.BASE_RECONSIDER, ACTIVE: probes, **dict.fromkeys(return_fit, fitted)}[arm]
    with (study.recovery.checked_recovery(watch_commands=True, repair_frame=True, repair_commands=True),
          live.checked_delay_route(delay), patch.object(live, 'reconsider', proposal)):
        result, _ = study.previous.live.run(design, identity, study.previous.PRIMARY, namespace, after_windows=True)
    return result, dict(**delay, **excitation_counts)


def compare(identity):
    family, law, draw = identity
    rows, shared = [], None
    for arm in ARMS:
        result, counts = run(PANELS[family], identity, arm)
        trace, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('compare matching worlds, changes and clocks')
        shared = result
        row = dict(family=family, law=law, draw=draw, arm=arm, **counts)
        if trace.get('refused'):
            rows.append(dict(row, refused=True, spent=trace['spent']))
            continue
        switch, scores = result['switch'], trace['scores']
        repaired = [item['finish'] - switch for item in trace['trials']
                    if item['approval'] and item['route'] == live.TAG and item['start'] >= switch]
        active = study.previous.live.slot.routes.active_route(dict(result, arms={arm: trace}), arm, 'final')
        rows.append(dict(row, refused=False, early=scores['early']['gain'], sampled=scores['sampled']['gain'],
                         final=scores['final']['gain'], cumulative=trace['cumulative_gain'], active=scores['final']['active'],
                         raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                         delayed_final=active == live.TAG, repaired=min(repaired, default=None)))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--families', nargs='+', choices=PANELS, default=tuple(PANELS))
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(args.families, range(args.first_draw, args.first_draw + args.draws))
             for law in PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
