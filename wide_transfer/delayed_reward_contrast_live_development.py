"""Measure live admission and recertification with shorter return designs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_reward_contrast_development as reward


direct, live, graph = reward.direct, reward.live, reward.graph
excitation = direct.excitation
REFERENCE, UNIFORM, PRIMARY = ARMS = 'full_randomized_return_fit', 'short_uniform_fit', 'short_directional_fit'
STAGED, QUALITY = 'extend_weak_directional_fit', .80
NAMESPACE = 'disclosed-live-directional-returns'


def nominate(trials, reference, capability, seed, stats, *, arm, amounts, charge=True):
    budget = direct.PROBES + reward.SHORT + graph.SCREEN + live.slot.RESERVE
    if not trials.clean or trials.available() < budget:
        return ()
    start = trials.world.spent
    stats['fit_trials'] += 1
    try:
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        variant = reward.ARMS[0] if arm == UNIFORM else reward.ARMS[1]
        threshold = QUALITY if arm == STAGED else None
        proposed, identified, ratio = reward.fit(trials, reference, commands, seed, variant,
                                                 reserve=live.slot.RESERVE, extend_below=threshold)
        if identified:
            stats['delay_checks'] += 1
            amounts.append(ratio)
        if not proposed:
            return ()
        delay, policy, transitions = proposed
        stats['last_delay'] = delay
        stats['nominations'] += 1
        return (((live.TAG, True, (delay, tuple(sorted(policy.items())), tuple(sorted(transitions.items())))), ()),)
    finally:
        if charge:
            stats['charge'] += trials.world.spent - start


def reconsider(trials, reference, capability, seed, archive, *, captured, stats, nominate, repair, **options):
    if archive:
        with patch.object(live, 'replay', partial(nominate, charge=False)):
            return excitation.BASE_RECONSIDER(trials, reference, capability, seed, archive, captured=captured,
                                             stats=stats, repair=repair, **options)
    passive = captured.get(trials, {}).get('baseline')
    if excitation.compact(passive):
        proposed = nominate(trials, reference, capability, seed, stats)
        if proposed or not trials.clean:
            return proposed, 'short_directional_return_candidate' if proposed else 'unverified_directional_return'
    return live.BASE_FALLBACK(trials, reference, capability, seed, None, **options)


def compare(identity, *, staged=False):
    family, law, draw, quiet = identity
    design = (SimpleNamespace(**dict(vars(excitation.disclosed), Episodes=excitation.QuietEpisodes))
              if quiet else reward.feedback.PANELS[family])
    rows, shared = [], None
    arms = (REFERENCE, PRIMARY, STAGED) if staged else ARMS
    for arm in arms:
        detected = dict(readout_alarms=0)
        repaired = dict(attempts=0, identified=0, nominations=0, charge=0)
        scouts = dict(scouts=0, supported=0, scout_charge=0)
        uncertainty = []
        repair = partial(graph.transport, counts=repaired)
        full = partial(excitation.reconsider, excitation=scouts, repair=repair)
        short = partial(reconsider, nominate=partial(nominate, arm=arm, amounts=uncertainty), repair=repair)
        renewal = graph.renewed_monitor(detected)
        with (patch.object(live, 'reconsider', full if arm == REFERENCE else short),
              patch.object(graph.monitor.runtime, 'PressureMemoryRenewal', renewal)):
            result, stats = live.run(design, identity[:3], live.PRIMARY, NAMESPACE)
        outcome, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('use matching worlds and checkpoints for the return design arms')
        shared = result
        switch, scores = result['switch'], outcome['scores']
        trials = [item['finish'] - switch for item in outcome['trials']
                  if item['approval'] and item['route'] == live.TAG and item['start'] >= switch]
        rows.append(dict(family=family, law=law, draw=draw, quiet=quiet, arm=arm, **stats, **scouts,
                         contrast_ratio=mean(uncertainty) if uncertainty else None, graph_repairs=repaired['nominations'],
                         early=scores['early']['gain'], final=scores['final']['gain'], after_edit=min(trials, default=None),
                         raw=outcome['any_raw_loss'], paid=outcome['paid_loss'], scope=outcome['scope_failure'],
                         active=scores['final']['active']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=12, type=int)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--staged', action='store_true')
    args = cli.parse_args()
    cases = ((family, law, draw, quiet) for (family, quiet), draw in
             product((*((name, False) for name in reward.feedback.PANELS), (excitation.storage, True)),
                     range(args.first_draw, args.first_draw + args.draws))
             for law in reward.feedback.PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        run = partial(compare, staged=args.staged)
        write_csv(args.output, [row for group in pool.map(run, cases) for row in group])
