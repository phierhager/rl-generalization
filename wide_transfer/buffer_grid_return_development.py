"""Fit payoff and compare support guards on one disclosed protected buffer draw."""

import argparse
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import action_history_return_fit as memory
from wide_transfer import buffer_bounded_effects_development as data
from wide_transfer import checked_grid_return as grid
from wide_transfer import checked_representation_local_guard as guarded
from wide_transfer import local_scope_action_history as incumbent
from wide_transfer.scope_monitor_tasks import KEEP


SEED, FIT, ASSESS = 'disclosed-buffer-blind-terminal-return-dec20', 96, 96


def collect(purpose, count, actor):
    with patch.object(data.guards.prior, 'panel', data.disclosed):
        return data.guards.prior.collect(data.disclosed.tasks.BUFFERS, 'observation', f'{SEED}:{purpose}', count, actor)


def run():
    def scout(_, commands, fallback):
        return data.guards.exploration.Repeated(commands, fallback, SEED)

    (episodes, commands, horizon), fit = collect('fit', FIT, scout)
    fitted = grid.propose(episodes, commands, horizon, KEEP)
    if fitted is None:
        raise ValueError('the disclosed fixture must exercise the checked grid')
    task = data.disclosed.TASKS[data.disclosed.tasks.BUFFERS]
    public, weights = incumbent.action_capacity(episodes, commands, task, 'observation', horizon, data.guards.WIDTH, labels=False)
    known = {(word, action) for words, pressed, _ in episodes for word, action in zip(words[:-1], pressed, strict=True)}
    result = []
    for guard in ('action_history', *grid.GUARDS):
        def actor(world, allowed, fallback):
            if allowed != commands:
                raise ValueError('the matched protected arms must have the fitted command interface')
            reference = data.disclosed.reference(world)
            if guard == 'action_history':
                actor = memory.ActionHistoryPolicy(public, weights, commands, fallback, memory.model.HISTORY)
                return guarded.Guard(actor, reference, public.labels, local=True)
            return grid.GridPolicy(fitted, reference, guard, public.labels)

        (assessed, _, _), charged = collect('eval', ASSESS, actor)
        draws = [reward for _, _, reward in assessed]
        decisions = sum(len(pressed) for _, pressed, _ in assessed)
        unseen = sum(action in commands and action != KEEP and (word, action) not in known
                     for words, pressed, _ in assessed for word, action in zip(words[:-1], pressed, strict=True))
        if charged != decisions + len(assessed):
            raise ValueError('every protected assessment interaction must be charged')
        result.append(dict(guard=guard, fit_resets=FIT, fit_interactions=fit, assessment_resets=ASSESS,
                           assessment_interactions=charged, novel_decisions=unseen / decisions,
                           raw_losses=sum(value < task.baseline for value in draws),
                           gain=(mean(draws) - task.baseline) / (task.ceiling - task.baseline)))
    return dict(scope_pairs=len(fitted[1]), results=result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_json(cli.parse_args().output, run())
