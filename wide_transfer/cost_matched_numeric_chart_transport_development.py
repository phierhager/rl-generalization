"""Compare archived credit with fresh fitting at the same measured interaction cost."""

import argparse
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate, product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import archived_numeric_chart_transport_development as transport


DRAWS = range(2309960, 2309972)
BASE_RESETS = (16, 32)
ALIGN_LIMIT = 262_144
pulse, build = transport.pulse, transport.build
prior = pulse.model.previous
FAMILIES = dict(transport.FAMILIES, **{name: prior.disclosed for name in (prior.FROST, prior.DELTA)})


def ordinary_fit(history, commands, fallback, horizon):
    chart = build.nominate_chart(history, commands, transport.unpaired.LAGS)
    actor = pulse.fit_actor(chart, history, commands, fallback, horizon)
    return chart, actor


def evaluate(item):
    family, draw = item
    panel = FAMILIES[family]
    seed = f'engineering-cost-matched-numeric-transport:{family}:{draw}'
    scout = pulse.model.CREDIT.ordinary.credit.protected_scout
    (archive, commands, fallback, horizon, _, _), archive_charge = scout(
        panel, (family, 'stationary', draw), f'{seed}:archive', count=48, with_witness=False)
    previous = pulse.fit_actor(None, archive, commands, fallback, horizon)
    old = pulse.evidence(archive, commands)
    old_echo = transport.echo_field(previous.geometry, *old, len(commands)) if previous and old is not None else None
    (current, _, _, _, _, charges), _ = scout(panel, (family, 'observation', draw), f'{seed}:current',
                                             count=BASE_RESETS[-1] + 3*transport.SCREEN, with_witness=False)
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, 'observation') - panel.FAMILIES[family].baseline

    def measure(policy, stage, resets):
        if policy is None:
            return None, 0
        observed, charge = pulse.review.probe(panel, family, 'observation', f'{seed}:{stage}', policy, resets)
        return mean(paid for _, _, paid in observed), charge

    rows = []
    for budget in BASE_RESETS:
        placed = current[:budget]
        chart, incumbent = ordinary_fit(placed, commands, fallback, horizon)
        target = pulse.evidence(placed, commands)
        viable = transport.align(chart, old, target, old_echo, len(commands), ALIGN_LIMIT) if all(
            item is not None for item in (chart, target, old_echo)) else ()
        alternatives = [transport.Rebound(previous, chart, option[1:]) for option in viable]
        selected, spent = incumbent, 0
        if alternatives:
            reference, spent = measure(incumbent, 'screen', transport.SCREEN)
            readings = [(actor, *measure(actor, 'screen', transport.SCREEN)) for actor in alternatives]
            candidate, quality, _ = max(readings, key=lambda item: item[1])
            if quality >= (reference if reference is not None else floor) + transport.SCREEN_MARGIN * span:
                selected = candidate
            spent += sum(value[2] for value in readings)
        cumulative = [0, *accumulate(charges[budget:])]
        before, after = bisect_right(cumulative, spent) - 1, bisect_left(cumulative, spent)
        if after == len(cumulative):
            raise ValueError('the fresh comparator needs every reserved additional reset')
        controls = {}
        for extra in {before, after}:
            if extra:
                _, actor = ordinary_fit(current[:budget+extra], commands, fallback, horizon)
            else:
                actor = incumbent
            control, _ = measure(actor, 'assessment', pulse.ASSESS)
            controls[extra] = (control - floor) / span if control is not None else 0.
        fitted = sum(charges[:budget])
        corrected, _ = measure(selected, 'assessment', pulse.ASSESS)
        rows.append(dict(family=family, draw=draw, fit=budget, transport_charge=fitted+spent, archive_charge=archive_charge,
                         fresh_charge_below=fitted+cumulative[before], fresh_charge_above=fitted+cumulative[after],
                         extra_below=before, extra_above=after, transport_offers=len(alternatives), chart=chart is not None,
                         chosen_archive=isinstance(selected, transport.Rebound),
                         fresh_gain_below=controls[before], fresh_gain_above=controls[after],
                         archive_gain=(corrected-floor) / span if corrected is not None else 0.))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = product(FAMILIES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for results in pool.map(evaluate, roster) for row in results])
