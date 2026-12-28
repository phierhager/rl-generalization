"""Compare policy variants within a reset context when observed membership is stable."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_feedback_goal_trials_development as direct
from wide_transfer.panel import REGIMES


graph, feedback, live = direct.graph, direct.feedback, direct.live
REPEATS, MAX_TRIALS = 2, 24
ARMS = 'pooled_goal_returns', 'within_reset_context_returns'


def initial_contexts(options):
    return {word: index for index, group in enumerate(options) for word, _ in group[0]}


def rules_at(delay, dynamics, options, indices):
    policy = tuple(sorted(item for group, variant in zip(options, indices, strict=True) for item in group[variant]))
    return (((live.TAG, True, (delay, policy, tuple(sorted(dynamics.items())))), ()),)


def conditional_nomination(trials, reference, delay, dynamics, options, seed):
    count = sum(map(len, options))
    if count * REPEATS > MAX_TRIALS:
        return ()
    contexts = initial_contexts(options)
    votes = [[[] for _ in group] for group in options]
    random = Random(f'{seed}:reset-context-choice')
    ranks = [random.sample(range(len(group)), len(group)) for group in options]
    for _ in range(MAX_TRIALS):
        choice = [min(order, key=lambda variant: len(observations[variant]))
                  for order, observations in zip(ranks, votes, strict=True)]
        rules = rules_at(delay, dynamics, options, choice)
        controller = live.restore(reference, trials.span - 1, rules, evidence=True)
        result = trials.sample(controller, 'within_reset_context_return')
        if result is None:
            return ()
        episode, raw = result
        words, _ = feedback.evidence.words_and_commands(episode)
        context = contexts.get(words[0])
        if context is None or any(contexts.get(word) != context for word in words):
            return ()
        votes[context][choice[context]].append(raw)
        if all(len(values) >= REPEATS for group in votes for values in group):
            winner = [max(range(len(group)), key=lambda index: mean(group[index])) for group in votes]
            return rules_at(delay, dynamics, options, winner)
    return ()


def proposals(design, family, law, seed, choose):
    world = design.Episodes(family, law, 0, seed)
    try:
        capability, ref = world.pressure_capability(), design.reference(world)
        commands = tuple(sorted(set(capability.allowed_commands) - {ref.fallback}))
        budget = (direct.PROBES + MAX_TRIALS + graph.SCREEN) * (world.interface.horizon + 1)
        trials = feedback.evidence.Trials(world, capability, budget, world.baseline, lambda _: world.raw)
        accepted, observation = (), None
        with patch.object(world, 'discovery_scope', True):
            model = direct.identify(trials, ref, commands, seed)
            options = direct.policy_options(model[1], commands) if model else ()
            record = choose(trials, ref, *model, options, seed) if options else ()
            if record:
                actor = live.restore(ref, trials.span - 1, record, evidence=True)
                tested = trials.gather(actor, graph.SCREEN, 'independent_reset_context_return')
                if len(tested) == graph.SCREEN:
                    observation = mean(raw for _, raw in tested) - world.baseline
                    if observation >= live.slot.MIN_GAIN * (1. - world.baseline):
                        accepted = record
        return accepted, world.spent, bool(model), observation, not trials.clean
    finally:
        world.close()


def compare(identity):
    family, law, draw, quiet = identity
    variants = direct.excitation
    design = (SimpleNamespace(**dict(vars(variants.disclosed), Episodes=variants.QuietEpisodes))
              if quiet else feedback.PANELS[family])
    seed = f'disclosed-within-reset-context-return:{family}:{draw}'
    rows = []
    for arm, nominate in zip(ARMS, (graph.nominate, conditional_nomination), strict=True):
        record, charge, identified, tested, scope = proposals(design, family, law, seed, nominate)
        gain, assessment_scope = 0., False
        if record:
            _, _, (delay, policy, dynamics) = record[0][0]

            def install(_commands, fallback):
                return feedback.Actor(fallback, delay, dict(policy), dict(dynamics))

            assessed, _, _, assessment_scope = feedback.gather(
                design, family, law, f'{seed}:fresh-assessment', feedback.ASSESS, install)
            if len(assessed) == feedback.ASSESS:
                gain = mean(value for _, _, value in assessed)
        rows.append(dict(family=family, law=law, draw=draw, quiet=quiet, arm=arm, charge=charge,
                         model=identified, nominated=bool(record), gain=gain, checked_gain=tested,
                         scope_failure=scope or assessment_scope))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=12, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    cases = ((family, law, draw, quiet) for (family, quiet), law, draw in
             product((*((name, False) for name in feedback.PANELS), (direct.excitation.storage, True)), REGIMES,
                     range(args.first_draw, args.first_draw + args.draws)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
