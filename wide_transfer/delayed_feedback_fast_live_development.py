"""Compare first trying reachable goals or fitting terminal returns in live delay recovery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_feedback_goal_trials_development as direct


graph, excitation, live = direct.graph, direct.excitation, direct.live
REFERENCE, PRIMARY = ARMS = 'active_probe_then_return_fit', 'reachable_goals_then_return_fit'
NAMESPACE = 'disclosed-early-delayed-goal-admission'


def nominate(trials, reference, capability, seed, stats, directed):
    budget = direct.PROBES + 2 * graph.MAX_PROPOSALS + graph.SCREEN + live.slot.RESERVE
    if not trials.clean or trials.available() < budget:
        return ()
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    start = trials.world.spent
    directed['direct_attempts'] += 1
    try:
        model = direct.identify(trials, reference, commands, seed)
        if model is None:
            return ()
        directed['direct_models'] += 1
        delay, transitions = model
        options = direct.policy_options(transitions, commands)
        if not options:
            return ()
        chosen = graph.nominate(trials, reference, delay, transitions, options, seed)
        if not chosen:
            return ()
        actor = live.restore(reference, trials.span - 1, chosen, evidence=True)
        tested = trials.gather(actor, graph.SCREEN, 'independent_short_goal_return')
        if len(tested) != graph.SCREEN or mean(raw for _, raw in tested) - trials.floor < live.slot.MIN_GAIN * (1. - trials.floor):
            return ()
        directed['direct_nominations'] += 1
        stats['delay_checks'] += 1
        stats['last_delay'] = delay
        stats['nominations'] += 1
        return chosen
    finally:
        directed['direct_charge'] += trials.world.spent - start


def reconsider(trials, reference, capability, seed, archive, *, captured, stats, excitation_stats, directed,
               repair, **options):
    passive = captured.get(trials, {}).get('baseline')
    if archive is None and excitation.compact(passive):
        proposal = nominate(trials, reference, capability, seed, stats, directed)
        if proposal or not trials.clean:
            return proposal, 'short_goal_candidate' if proposal else 'unverified_short_goal_candidate'
    return excitation.reconsider(trials, reference, capability, seed, archive, captured=captured, stats=stats,
                                 excitation=excitation_stats, repair=repair, **options)


def compare(identity):
    family, law, draw, quiet = identity
    design = (SimpleNamespace(**dict(vars(excitation.disclosed), Episodes=excitation.QuietEpisodes))
              if quiet else live.feedback.PANELS[family])
    rows, shared = [], None
    for arm in ARMS:
        detectors = dict(readout_alarms=0)
        repairs = dict(attempts=0, identified=0, nominations=0, charge=0)
        scouts = dict(scouts=0, supported=0, scout_charge=0)
        directed = dict(direct_attempts=0, direct_models=0, direct_nominations=0, direct_charge=0)
        repair = partial(graph.transport, counts=repairs)
        base = partial(excitation.reconsider, excitation=scouts, repair=repair)
        fitted = partial(reconsider, excitation_stats=scouts, directed=directed, repair=repair)
        renewal = graph.renewed_monitor(detectors)
        with (patch.object(live, 'reconsider', fitted if arm == PRIMARY else base),
              patch.object(graph.monitor.runtime, 'PressureMemoryRenewal', renewal)):
            result, stats = live.run(design, identity[:3], live.PRIMARY, NAMESPACE)
        outcome, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('use matching task, edit and clocks for the two live learners')
        shared = result
        edit, scores = result['switch'], outcome['scores']
        completed = [item['finish'] - edit for item in outcome['trials']
                     if item['approval'] and item['route'] == live.TAG and item['start'] >= edit]
        rows.append(dict(family=family, law=law, draw=draw, quiet=quiet, arm=arm, **stats, **scouts, **directed,
                         graph_attempts=repairs['attempts'], graph_nominations=repairs['nominations'],
                         readout_alarms=detectors['readout_alarms'], early=scores['early']['gain'],
                         final=scores['final']['gain'], repaired=min(completed, default=None),
                         active=scores['final']['active'], raw=outcome['any_raw_loss'],
                         paid=outcome['paid_loss'], scope=outcome['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=12, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    cases = ((family, law, draw, quiet) for (family, quiet), draw in
             product((*((name, False) for name in live.feedback.PANELS), (excitation.storage, True)),
                     range(args.first_draw, args.first_draw + args.draws))
             for law in live.feedback.PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
