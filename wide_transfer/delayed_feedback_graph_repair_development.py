"""Use current protected returns to resolve ambiguous assignments of delayed state."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import completed_window_monitor_development as monitor
from wide_transfer import delayed_feedback_live_development as live
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform


REFERENCE, GRAPH, PRIMARY = ARMS = 'fresh_delay_aware_fit', 'checked_delay_graph_reassignment', 'readout_watch_and_graph_repair'
MODEL, CALIBRATION, REPEATS, SCREEN, MAX_PROPOSALS = 8, 4, 2, 4, 7
NAMESPACE = 'disclosed-delayed-feedback-graph-repair'
ALARM = 'complete_episode_outside_delayed_readout'
feedback = live.feedback


def components(graph, commands):
    words = {word for word, _ in graph}
    if not words or any({graph.get((word, action)) for word in words} != words for action in commands):
        return ()
    pending, groups = set(words), []
    while pending:
        visited, search = set(), [min(pending)]
        while search:
            word = search.pop()
            if word in visited:
                continue
            visited.add(word)
            search.extend(graph[word, action] for action in commands)
        pending.difference_update(visited)
        groups.append(tuple(sorted(visited)))
    return tuple(groups)


def aligned_actions(old, found, old_root, new_root, policy, commands):
    mapping, choices, search = {}, {}, [(old_root, new_root)]
    while search:
        prior, present = search.pop()
        if prior in mapping:
            if mapping[prior] != present:
                return ()
            continue
        if present in choices:
            return ()
        mapping[prior], choices[present] = present, policy[prior]
        search.extend((old[prior, action], found[present, action]) for action in commands)
    return tuple(sorted(choices.items()))


def assignments(old, new, policy, commands):
    before, after = components(old, commands), components(new, commands)
    if not before or sorted(map(len, before)) != sorted(map(len, after)):
        return ()
    candidates = []
    for group in after:
        options = {aligned_actions(old, new, first[0], origin, policy, commands)
                   for first, origin in product(before, group) if len(first) == len(group)}
        options.discard(())
        if not options:
            return ()
        candidates.append(tuple(sorted(options)))
    return tuple(candidates)


def nominate(trials, reference, delay, graph, options, seed):
    layout = tuple((index, variant) for index, group in enumerate(options) for variant in range(1, len(group)))
    if len(layout) >= MAX_PROPOSALS:
        return ()
    local = Random(f'{seed}:single-group-assignments')
    probes = [(None, 0), *layout] * REPEATS
    local.shuffle(probes)
    votes = {(None, 0): [], **{pair: [] for pair in layout}}

    def rules_at(indices):
        table = tuple(sorted(item for group, index in zip(options, indices, strict=True) for item in group[index]))
        return (((live.TAG, True, (delay, table, tuple(sorted(graph.items())))), ()),)

    for group, alternative in probes:
        choice = [0] * len(options)
        if group is not None:
            choice[group] = alternative
        actor = live.restore(reference, trials.span - 1, rules_at(choice), evidence=True)
        outcome = trials.sample(actor, 'verified_graph_direction_return')
        if outcome is None:
            return ()
        votes[group, alternative].append(outcome[1])
    winning = [max(range(len(group)), key=lambda i: mean(votes[(index, i) if i else (None, 0)]))
               for index, group in enumerate(options)]
    return rules_at(winning)


def transport(trials, reference, capability, seed, archive, counts):
    budget = MODEL + CALIBRATION + MAX_PROPOSALS * REPEATS + SCREEN + live.slot.RESERVE
    if not trials.clean or trials.available() < budget:
        return ()
    start = trials.world.spent
    counts['attempts'] += 1
    try:
        rules, previous_gain = archive
        _, _, (_, old_policy, old_graph) = rules[0][0]
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        explore = DeadlineController(Uniform(commands, reference.fallback, f'{seed}:check-graph'))
        sampled = trials.gather(explore, MODEL + CALIBRATION, 'protected_current_transition_graph')
        if len(sampled) != MODEL + CALIBRATION:
            return ()
        episodes = [(*feedback.evidence.words_and_commands(trial, include_terminal=True), score - trials.floor)
                    for trial, score in sampled]
        before, check = episodes[:MODEL], episodes[MODEL:]
        words = {word for evidence, _, _ in before for word in evidence[:-1]}
        if len(words) != len(old_policy):
            return ()
        models = [feedback.transition_map(feedback.transition_rows(before, delay), 4) for delay in feedback.DELAYS]
        evaluated = [feedback.predict_score(feedback.transition_rows(check, delay), model, len(words))
                     for delay, model in zip(feedback.DELAYS, models, strict=True)]
        delay, runner_up = sorted(feedback.DELAYS, key=lambda d: evaluated[d], reverse=True)[:2]
        if (not delay or evaluated[delay][0] - evaluated[runner_up][0] < live.MIN_PREDICTION_ADVANTAGE
                or evaluated[delay][1] < live.MIN_MODAL_ACCURACY):
            return ()
        current = {key: feedback.modal(data) for key, data in models[delay].items()}
        options = assignments(dict(old_graph), current, dict(old_policy), commands)
        if not options:
            return ()
        counts['identified'] += 1
        chosen = nominate(trials, reference, delay, current, options, seed)
        if not chosen:
            return ()
        candidate = live.restore(reference, trials.span - 1, chosen, evidence=True)
        checked = trials.gather(candidate, SCREEN, 'independent_graph_reassignment_gain')
        lower = max(live.slot.MIN_GAIN * (1. - trials.floor), live.slot.RETAINED * previous_gain)
        if len(checked) == SCREEN and mean(raw for _, raw in checked) - trials.floor >= lower:
            counts['nominations'] += 1
            return chosen
        return ()
    finally:
        counts['charge'] += trials.world.spent - start


def renewed_monitor(counts):
    class Renewal(monitor.BASE_RENEWAL):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.disappeared = False

        def pair_wrapper(self, pair):
            parent = super().pair_wrapper(pair)

            def checked(native, wrapped, baseline, policy, mode, order, score, floor):
                result = parent(native, wrapped, baseline, policy, mode, order, score, floor)
                episode, _, reference, _, receipts = result
                actor = getattr(policy, 'base', None)
                self.disappeared = False
                if (isinstance(actor, feedback.Actor) and episode is not None and reference is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)
                        and len(episode.trace) >= wrapped.interface.horizon - 1 and episode.trace[-1][2].done):
                    words, _ = feedback.evidence.words_and_commands(episode)
                    self.disappeared = not any(word in actor.policy for word in words)
                return result

            return checked

        def watch_type(self, watch):
            parent, renewal = super().watch_type(watch), self

            class Watch(parent):
                def alarm(self, candidate, baseline):
                    cause = super().alarm(candidate, baseline)
                    if cause is None and renewal.disappeared:
                        counts['readout_alarms'] += 1
                        renewal.disappeared = False
                        return ALARM
                    return cause

            return Watch

    return Renewal


def compare(identity):
    family, law, draw = identity
    rows, shared = [], None
    for arm in ARMS:
        counts = dict(attempts=0, identified=0, nominations=0, charge=0, readout_alarms=0)
        callback = partial(transport, counts=counts) if arm != REFERENCE else None
        reconsider = partial(live.reconsider, repair=callback)
        renewal = renewed_monitor(counts) if arm == PRIMARY else monitor.BASE_RENEWAL
        with (patch.object(live, 'reconsider', reconsider),
              patch.object(monitor.runtime, 'PressureMemoryRenewal', renewal)):
            result, _ = live.run(feedback.PANELS[family], identity, live.PRIMARY, NAMESPACE)
        trace, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('delay repair comparisons require matched worlds and clocks')
        shared = result
        clocks, edit = trace['scores'], result['switch']
        repairs = [attempt['finish'] - edit for attempt in trace['trials']
                   if attempt['approval'] and attempt['route'] == live.TAG and attempt['start'] >= edit]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **counts, early=clocks['early']['gain'],
                         final=clocks['final']['gain'], cumulative=trace['cumulative_gain'],
                         repaired=min(repairs, default=None), active=clocks['final']['active'],
                         raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=12, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(feedback.PANELS, range(args.first_draw, args.first_draw + args.draws))
             for law in feedback.PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
