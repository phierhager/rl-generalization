"""Test whether repeated randomization needs the earlier distinguishing reading."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import history_return_contrast_development as model
from wide_transfer import history_return_live_development as live
from wide_transfer import repeated_history_assignment_development as assignment
from wide_transfer import repeated_history_transfer_external as disclosed
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


SHORT, DISTINCT = ARMS = 'current_previous', 'current_distinct_history'
NAMESPACE = 'disclosed-retained-reading-assignments'
PANELS = {**dict.fromkeys(disclosed.NOMINATIONS, disclosed), model.design.task_catalogue()[0].FORECAST: model.design}


class DistinctReadings(assignment.Repeated):
    def start(self, observation):
        self.assignments = {}
        return model.unwrap(observation), None, None

    def advance(self, state, _command, observation):
        word = model.unwrap(observation)
        return state if word == state[0] else (word, state[0], state[1])


def targeted_variation(panel, family, law, data, commands, horizon):
    teacher = panel.template.PublicPolicy(panel.TASKS[family], law)
    energy = []
    for observations, pressed, _ in data:
        context = teacher.start(observations[0])
        score = 0.
        for age, actual in enumerate(pressed):
            preferred = teacher.action(context, horizon - age)
            if preferred != KEEP and actual in commands:
                score += int(actual == preferred) - int(actual == KEEP)
            if age + 1 < len(pressed):
                context = teacher.advance(context, actual, observations[age + 1])
        energy.append((score / horizon) ** 2)
    return mean(energy)


def fixed(identity, *, arms=((SHORT, assignment.Repeated), (DISTINCT, DistinctReadings)), namespace=NAMESPACE):
    family, law, draw = identity
    panel = PANELS[family]
    seed = f'{namespace}:fixed:{family}:{draw}'
    scout, commands, charge, failed = model.feedback.gather(panel, family, law, f'{seed}:scout', live.SCOUT,
        lambda available, fallback: model.feedback.Uniform(available, fallback, f'{seed}:uniform-scout'))
    if failed or len(scout) != live.SCOUT:
        raise ValueError('require a shared, authenticated scouting log')
    horizon = panel.FAMILIES[family].horizon
    rows = []
    for arm, explore in arms:
        records, remaining, cost, invalid = model.feedback.gather(panel, family, law, f'{seed}:fit',
            live.FIT - live.SCOUT, lambda available, fallback: explore(available, fallback, f'{seed}:assigned'))
        if invalid or commands != remaining or len(records) != live.FIT - live.SCOUT:
            raise ValueError('both assignment arms need the same number of authenticated resets')
        data = scout + records
        features, weights = model.fit_returns(data, commands, model.HISTORY, horizon)

        def candidate(_, fallback):
            return live.CheckedPolicy(features, weights, commands, fallback, model.HISTORY)

        evaluated, _, spent, scope = model.feedback.gather(panel, family, law, f'{seed}:assessment',
                                                            model.ASSESS, candidate)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, training_charge=charge + cost,
                         assessment_charge=spent, completed=len(evaluated), scope=scope,
                         assignment_energy=assignment.assignment_energy(data, commands, horizon),
                         teacher_direction_energy=targeted_variation(panel, family, law, data, commands, horizon),
                         gain=mean(raw for _, _, raw in evaluated) if len(evaluated) == model.ASSESS else None))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, default=2278700)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=2)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = product(PANELS, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(fixed, roster) for row in group])
