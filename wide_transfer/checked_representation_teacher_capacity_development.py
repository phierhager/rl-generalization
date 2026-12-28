"""Measure representation headroom with public-witness action labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_representation_admission_study as prior
from wide_transfer import first_disagreement_comparison as evidence
from wide_transfer import history_return_teacher_diagnostic as teacher
from wide_transfer import repeated_history_assignment_development as exploration


CASES = (*prior.CASES, (prior.CASES[0][0], 'stationary'))
DRAWS = range(2314500, 2314508)
FIT, TEST = 96, 48
ORIGINAL, WIDER = 10, 96
model, live, panel = teacher.model, teacher.live, prior.probe.design


def collect(family, law, stream, count, actor):
    def replay(trials, capability):
        fallback = trials.world.interface.fallback
        commands = tuple(sorted(set(capability.allowed_commands)-{fallback}))
        horizon = trials.world.interface.horizon
        policy = live.DeadlineController(actor(trials.world, commands, fallback))
        sample = live.histories(trials.gather(policy, count, 'teacher_capacity_protected'))
        if len(sample) != count:
            raise ValueError('capacity comparisons require every authenticated protected reset')
        return sample, commands, horizon

    return evidence.protected(panel, family, law, stream, count, replay)


def capacity(data, commands, task, law, horizon, vocabulary, *, labels):
    with patch.object(model, 'LIMIT', vocabulary):
        if labels:
            features, weights, _ = teacher.teach(data, commands, task, law, horizon)
            return features, weights
        return model.fit_returns(data, commands, model.HISTORY, horizon)


def measure(family, law, draw):
    seed = f'disclosed-checked-representation-teacher-capacity:{family}:{law}:{draw}'

    def scout(_, commands, fallback):
        return exploration.Repeated(commands, fallback, f'{seed}:scout-actions')

    def witness(world, _commands, _fallback):
        return panel.template.witness(world, law)

    (source, commands, horizon), charged = collect(family, law, f'{seed}:fit:logged', FIT, scout)
    (demonstrated, teacher_commands, teacher_horizon), demonstration_charge = collect(
        family, law, f'{seed}:fit:demonstrated', FIT, witness)
    if commands != teacher_commands or horizon != teacher_horizon or charged != demonstration_charge:
        raise ValueError('supervision comparisons must share commands, horizon and source charge')

    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law)-panel.FAMILIES[family].baseline
    for name, data, supply_labels, size in (
            ('logged_terminal_original', source, False, ORIGINAL),
            ('logged_teacher_original', source, True, ORIGINAL),
            ('logged_teacher_wider', source, True, WIDER),
            ('demonstrated_teacher_wider', demonstrated, True, WIDER)):
        features, weights = capacity(data, commands, panel.TASKS[family], law, horizon, size, labels=supply_labels)

        def policy(_, _commands, fallback):
            return live.CheckedPolicy(features, weights, commands, fallback, model.HISTORY)

        (assessed, _, _), charge = collect(family, law, f'{seed}:compare', TEST, policy)
        yield summarize(family, law, draw, name, assessed, charge, charged, floor, span, horizon, len(features.labels))
    for name, policy in (('repeated_reference', scout), ('public_witness', witness)):
        (assessed, _, _), charge = collect(family, law, f'{seed}:compare', TEST, policy)
        yield summarize(family, law, draw, name, assessed, charge, charged, floor, span, horizon, None)


def summarize(family, law, draw, name, assessed, charge, trained, floor, span, horizon, capacity_used):
    if sum(len(actions)+1 for _, actions, _ in assessed) != charge:
        raise ValueError('the assessment must meter each reset and each command')
    early = sum(len(actions)+1 < horizon for _, actions, _ in assessed)
    return dict(family=family, law=law, draw=draw, arm=name, fit_charge=trained, assessment_charge=charge,
                vocabulary=capacity_used, assessed=len(assessed), early_retreat=early,
                positive=sum(value > floor for _, _, value in assessed),
                gain=(mean(value for _, _, value in assessed)-floor)/span)


def evaluate(task):
    return list(measure(*task))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = ((family, law, draw) for (family, law), draw in product(CASES, DRAWS[:1] if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
