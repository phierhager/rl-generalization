"""Test decision-directed return trials after identifying delayed controlled state."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_feedback_excitation_development as excitation
from wide_transfer import delayed_feedback_graph_repair_development as graph
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


live, feedback = graph.live, graph.feedback
PROBES, MODEL, CALIBRATION = 16, 10, 6
ARMS = 'randomized_return_fit', 'checked_goal_comparisons'


def reachable(root, transitions, commands):
    visited, pending = {root}, [root]
    while pending:
        word = pending.pop()
        reached = {transitions[word, action] for action in commands if (word, action) in transitions}
        pending.extend(reached - visited)
        visited.update(reached)
    return visited


def policy_options(transitions, commands):
    words = {word for word, _ in transitions} | set(transitions.values())
    if not words:
        return ()
    by_target = defaultdict(set)
    for (word, _), following in transitions.items():
        by_target[following].add(word)
    reach = {word: reachable(word, transitions, commands) for word in words}
    groups = {tuple(sorted(other for other in reach[word] if word in reach[other])) for word in words}
    options = []
    for group in sorted(groups):
        variants = set()
        for goal in group:
            distances, queue = {goal: 0}, deque((goal,))
            while queue:
                reached = queue.popleft()
                for prior in sorted((by_target[reached] & set(group)) - set(distances)):
                    distances[prior] = distances[reached] + 1
                    queue.append(prior)

            def chosen(word):
                observed = [action for action in commands if transitions.get((word, action)) in distances]
                return min(observed, key=lambda action: (distances[transitions[word, action]], action == KEEP, action),
                           default=KEEP)

            variants.add(tuple((word, chosen(word)) for word in group))
        options.append(tuple(sorted(variants)))
    return tuple(options)


def identify(trials, reference, commands, seed):
    actor = DeadlineController(excitation.Scout(commands, reference.fallback, f'{seed}:model-pulses'))
    samples = trials.gather(actor, PROBES, 'short_model_identification_trials')
    if len(samples) != PROBES:
        return None
    episodes = [(*feedback.evidence.words_and_commands(path), raw - trials.floor) for path, raw in samples]
    fitting, held = episodes[:MODEL], episodes[MODEL:]
    vocabulary = {word for path, _, _ in fitting for word in path}
    if not 1 < len(vocabulary) <= 32:
        return None
    models = [feedback.transition_map(feedback.transition_rows(fitting, delay), 3) for delay in feedback.DELAYS]
    checked = [feedback.predict_score(feedback.transition_rows(held, delay), model, len(vocabulary))
               for delay, model in zip(feedback.DELAYS, models, strict=True)]
    best, second = sorted(feedback.DELAYS, key=checked.__getitem__, reverse=True)[:2]
    if (not best or checked[best][0] - checked[second][0] < live.MIN_PREDICTION_ADVANTAGE
            or checked[best][1] < live.MIN_MODAL_ACCURACY):
        return None
    return best, {key: feedback.modal(counts) for key, counts in models[best].items()}


def plan(design, family, law, seed):
    world = design.Episodes(family, law, 0, seed)
    try:
        capability, ref = world.pressure_capability(), design.reference(world)
        commands = tuple(sorted(set(capability.allowed_commands) - {ref.fallback}))
        trials = feedback.evidence.Trials(world, capability, (PROBES + 2 * graph.MAX_PROPOSALS + graph.SCREEN)
                                          * (world.interface.horizon + 1), world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            acquired = identify(trials, ref, commands, seed)
            options = policy_options(acquired[1], commands) if acquired else ()
            record = graph.nominate(trials, ref, *acquired, options, seed) if options else ()
            tested = []
            if record:
                candidate = live.restore(ref, trials.span - 1, record, evidence=True)
                tested = trials.gather(candidate, graph.SCREEN, 'independent_goal_return_check')
            passed = (len(tested) == graph.SCREEN
                      and mean(raw for _, raw in tested) - world.baseline >= live.slot.MIN_GAIN * (1. - world.baseline))
        return record if passed else (), world.spent, bool(acquired), sum(len(group) for group in options), not trials.clean
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design = feedback.PANELS[family]
    seed = f'disclosed-delay-goal-comparisons:{family}:{draw}'
    gathered = feedback.gather(
        design, family, law, f'{seed}:random-fit', live.FIT + live.CALIBRATION,
        lambda commands, fallback: feedback.Uniform(commands, fallback, f'{seed}:random-fit'),
    )
    data, commands, cost, scope = gathered
    trained = data[:live.FIT]
    calibration = data[live.FIT:]
    observed = tuple(sorted({word for path, _, _ in trained for word in path[:-1]}))
    supported = len(data) == live.FIT + live.CALIBRATION and 1 < len(observed) <= 32
    record = ()
    if supported:
        models = [feedback.transition_map(feedback.transition_rows(trained, delay), 8) for delay in feedback.DELAYS]
        best = max(feedback.DELAYS, key=lambda delay: feedback.predict_score(
            feedback.transition_rows(calibration, delay), models[delay], len(observed)))
        policy, successors = feedback.make_policy(observed, commands, models[best], trained, best)
        record = (((live.TAG, True, (best, tuple(sorted(policy.items())), tuple(sorted(successors.items())))), ()),)
    targeted = plan(design, family, law, f'{seed}:directed-fit')
    rows = []
    for arm, (rules, charge, model, options, failed) in zip(ARMS, ((record, cost, supported, 0, scope), targeted), strict=True):
        gain, assessment_loss = 0., False
        if rules:
            _, _, (delay, policy, successors) = rules[0][0]
            assessed, _, _, assessment_loss = feedback.gather(
                design, family, law, f'{seed}:independent', feedback.ASSESS,
                lambda _commands, fallback: feedback.Actor(fallback, delay, dict(policy), dict(successors)),
            )
            gain = mean(value for _, _, value in assessed) if len(assessed) == feedback.ASSESS else 0.
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, identified=model, nominated=bool(rules),
                         options=options, gain=gain, fit_charge=charge, scope_failure=failed or assessment_loss))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=12, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    cases = product(feedback.PANELS, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
