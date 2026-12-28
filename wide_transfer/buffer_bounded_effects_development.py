"""Measure learned bounded-grid updates using a supplied buffer reading layout."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import buffer_censored_decision_diagnostic as metric
from wide_transfer import checked_grid_effects as checked
from wide_transfer import live_action_history_scope_transfer_external as disclosed
from wide_transfer import local_scope_observation_support as guards


Buffer = metric.CensoredBuffers
BUDGETS, ASSESS = (16, 32, 48, 96), 48


def decode(word):
    code = Buffer.decode_observation(word)
    context, value = divmod(code, Buffer.hidden + 2 * Buffer.bins - 1)
    state = divmod(value, Buffer.bins) if value < Buffer.hidden else None
    return checked.Reading(context, state, sum(state) if state is not None else value - Buffer.hidden)


def collect(count, purpose, *, decoder=decode):
    namespace = f'disclosed-buffer-bounded-effects-dec20:{purpose}'

    def scout(_, allowed, fallback):
        return guards.exploration.Repeated(allowed, fallback, namespace)

    with patch.object(guards.prior, 'panel', disclosed):
        (episodes, commands, _), charge = guards.prior.collect(disclosed.tasks.BUFFERS, 'observation', namespace, count, scout)
    if charge != sum(len(pressed) + 1 for _, pressed, _ in episodes):
        raise ValueError('every training or assessment command must be accounted for')
    return [(tuple(map(decoder, words)), pressed) for words, pressed, _ in episodes], commands, charge


def replay_world(episode, edit=None):
    readings, commands = episode
    states, revised = [readings[0].coordinate], [readings[0]]
    for index, command in enumerate(commands):
        before, after = readings[index:index + 2]
        law = 'dynamics' if edit is not None and index >= edit else 'observation'
        state = Buffer.transition(states[-1], before.context // 2, command, law)
        states.append(state)
        revised.append(checked.Reading(after.context, state if after.coordinate is not None else None, sum(state)))
    if edit is None and tuple(revised) != readings:
        raise ValueError('the supplied layout must reconstruct every observation in the original protected law')
    return revised, states


def assess(model, data, seen):
    clean = masked = missed = 0
    covers, singletons, exact, optimal, guarantees, unseen, delays = [], [], [], [], [], [], []
    for reset, episode in enumerate(data):
        readings, actions = episode
        notes = list(checked.replay(readings, actions, model))
        clean += len(notes) == len(readings) and not notes[-1].contradicted
        _, truth = replay_world(episode)
        for index, note in enumerate(notes[:-1]):
            if note.reading.coordinate is not None:
                if index:
                    exact.append(note.prior_states == {note.reading.coordinate})
                continue
            masked += 1
            covers.append(truth[index] in note.states)
            singletons.append(note.states == {truth[index]})
            if note.states:
                inputs = divmod(note.reading.context, 2)
                local = [metric.credit(value, *inputs) for value in note.states]
                bounds = [min(values) for values in zip(*local, strict=True)]
                best = max(range(len(bounds)), key=bounds.__getitem__)
                optimal.append(bounds[best] >= 1. - metric.TOLERANCE)
                guarantees.append(bounds[best])
                unseen.append((note.reading.context, metric.COMMANDS[best], truth[index]) not in seen)
        edit = 24 + (19 * reset) % 63
        changed, _ = replay_world(episode, edit)
        latched = next((k for k, note in enumerate(checked.replay(changed, actions, model)) if note.contradicted), None)
        if latched is None:
            missed += 1
        elif latched <= edit:
            raise ValueError('an arbitrary-time dynamics edit must leave its original prefix intact')
        else:
            delays.append(latched - edit)
    return dict(clean_assessment_episodes=clean, masked_decisions=masked, state_coverage=mean(covers),
                masked_exact_state=mean(singletons), exact_forecast_before_reveal=mean(exact),
                common_optimal_command=mean(optimal), guaranteed_local_credit=mean(guarantees),
                choices_without_direct_transition=mean(unseen), detected_dynamics_edits=len(delays),
                missed_dynamics_edits=missed, mean_detection_delay=mean(delays) if delays else None,
                longest_detection_delay=max(delays, default=None))


def run():
    fit, allowed, _ = collect(BUDGETS[-1], 'fit')
    independent, _, assessed = collect(ASSESS, 'validation')
    results = []
    for resets in BUDGETS:
        source = fit[:resets]
        edges = checked.revealed_edges(source)
        seen = {(context, action, before) for (context, action), records in edges.items() for before, _ in records}
        for estimator in (checked.BoundedEffects, checked.RecordedEffects):
            model = estimator(Buffer.bins, edges)
            for context, action, value in product(range(6), allowed, model.grid):
                successor = Buffer.transition(value, context // 2, action, 'observation')
                if successor not in model.outcomes(context, action, value):
                    raise ValueError('the fitted set excluded a transition of the disclosed protected law')
            results.append(dict(estimator=estimator.__name__, fitting_resets=resets, assessment_resets=ASSESS,
                                fit_interactions=sum(len(pressed) + 1 for _, pressed in source),
                                assessment_interactions=assessed, observed_state_commands=len(seen),
                                **assess(model, independent, seen)))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_json(cli.parse_args().output, run())
