"""Measure information and command relevance under independently fitted continuations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import action_time_contrast_development as timing
from wide_transfer import exclusive_readout_development as reader
from wide_transfer import program_disagreement_screen_development as programs
from wide_transfer.envelope_learner import DeadlineController


PANELS = {family: timing.PANELS[family] for family in (
    timing.earlier.tasks.STACK, reader.GROUP, timing.earlier.tasks.CONVERTER, timing.MELODY)}
NAMESPACE = 'disclosed-learned-decision-time'
DEPENDENCE = 'downstream_decision_dependence'
FIT_HISTORIES = 8


def grouping_actor(world, design, frame, commands, polarity, binding):
    reference = design.reference(world)
    if not binding:
        return DeadlineController(reference)
    return DeadlineController(reader.Reader(reference, frame, commands, polarity, binding))


def program_actor(world, design, rules):
    return programs.live.restore(design.reference(world), world.interface.horizon, rules)


def fit(design, family, law, seed):
    if family == reader.GROUP:
        frame, commands, polarity, _ = reader.learn(design, family, law, seed)
        binding, _ = reader.bind(design, family, law, seed, frame, commands, polarity,
                                 accumulate=True) if polarity else ((), 0)
        build = partial(grouping_actor, design=design, frame=frame, commands=commands,
                        polarity=polarity, binding=binding)
        return build, 'learned_reply' if binding else 'retreat'
    rules, mode = programs.fit(design, family, law, seed)
    return partial(program_actor, design=design, rules=rules[1]), mode or 'pooled_program'


def inputs(trial):
    return (trial.observation, *(outcome.observation for _, _, outcome in trial.trace))


def with_donor_word(observation, donor, age):
    return (donor[age][0], *observation[1:]) if age < len(donor) else observation


def divergence(actor, trial, donor, points):
    readings = inputs(trial)
    contexts = [actor.representation.start(readings[0])]
    for age, (remaining, action, _) in enumerate(trial.trace):
        if actor.action(contexts[-1], remaining) != action:
            raise ValueError('the unedited continuation must reproduce all logged actions')
        contexts.append(actor.representation.advance(contexts[-1], action, readings[age + 1]))
    found = np.zeros(points, dtype=float)
    for age in range(min(points, len(trial.trace))):
        edited = with_donor_word(readings[age], donor, age)
        if edited != readings[age]:
            alternate = (actor.representation.start(edited) if age == 0 else
                         actor.representation.advance(contexts[age - 1], trial.trace[age - 1][1], edited))
            for future in range(age, len(trial.trace)):
                available, intended, _ = trial.trace[future]
                if actor.action(alternate, available) != intended:
                    found[age] = 1.
                    break
                alternate = actor.representation.advance(alternate, intended, readings[future + 1])
    return found


class ReplaceReadings(timing.Intervention):
    def __init__(self, actor, position, length, donor):
        super().__init__(actor, position, length, ())
        self.donor, self.replaced = donor, 0

    def reading(self, age, observation):
        if self.position <= age < self.position + self.length:
            edited = with_donor_word(observation, self.donor, age)
            self.replaced += int(edited != observation)
            return edited
        return observation

    def start(self, observation):
        return super().start(self.reading(0, observation))

    def advance(self, state, action, observation):
        return super().advance(state, action, self.reading(state[0] + 1, observation))

    def action(self, state, remaining, abort=False):
        return self.actor.action(state[1], remaining, abort)


def evaluate(design, family, law, seed, build, count, intervene=None):
    world = design.Episodes(family, law, 0, seed)
    try:
        actor = build(world)
        wrapper = intervene(actor) if intervene else None
        action_policy = DeadlineController(wrapper) if wrapper else actor
        trials = timing.passive.trials_for(world, count)
        with patch.object(world, 'discovery_scope', True):
            rows = trials.gather(action_policy, count, 'matched_learned_continuation')
        if len(rows) != count:
            raise ValueError('independent continuation assessments require the complete checked cohort')
        scale = design.ceiling(family, law) - world.baseline
        return [(trial, (raw - world.baseline) / scale) for trial, raw in rows], actor, world.spent, wrapper
    finally:
        world.close()


def compare(identity):
    family, law, draw = identity
    design = PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    build, mode = fit(design, family, law, f'{seed}:fit-policy')
    words, actions, commands, period, _, scout_charge = timing.scout(design, family, law, seed)
    activity, response = timing.contrasts(words, actions, commands, period)
    histories, actor, dependency_charge, _ = evaluate(design, family, law, f'{seed}:dependency', build, FIT_HISTORIES)
    paired = histories[1:] + histories[:1]
    dependence = np.mean([divergence(actor, trial, inputs(donor), len(response))
                          for (trial, _), (donor, _) in zip(histories, paired, strict=True)], axis=0)
    grid = np.rint(np.linspace(0, len(response) - 1, timing.MOMENTS)).astype(int)
    order = dict(evenly_spaced=grid, observation_activity=np.argsort(-activity, kind='stable'),
                 randomized_action_contrast=np.argsort(-response, kind='stable'))
    order[DEPENDENCE] = sorted(range(len(response)), key=lambda age: (
        -dependence[age], min(abs(age - point) for point in grid), age))
    test_seed = f'{seed}:test'
    baseline, _, _, _ = evaluate(design, family, law, test_seed, build, 1)
    donors, _, _, _ = evaluate(design, family, law, f'{seed}:validation-donor', build, 1)
    donor, gain = inputs(donors[0][0]), baseline[0][1]
    cached, rows = {}, []
    interventions = dict(command=partial(timing.Intervention, commands=commands),
                         observation=partial(ReplaceReadings, donor=donor))
    for ranking, selected in order.items():
        for age, length, treatment in product(timing.spaced(selected), (1, 4), interventions):
            key = age, length, treatment
            if key not in cached:
                intervention = partial(interventions[treatment], position=age, length=length)
                result, _, charge, wrapper = evaluate(design, family, law, test_seed, build, 1, intervention)
                cached[key] = result[0][1], charge, getattr(wrapper, 'replaced', '')
            outcome, charged, changed = cached[key]
            rows.append(dict(family=family, law=law, draw=draw, policy_mode=mode, arm=ranking, position=age,
                             length=length, treatment=treatment, dependence=float(dependence[age]),
                             gain=gain, substituted_gain=outcome, effect=gain - outcome, changed_readings=changed,
                             scout_charge=scout_charge, dependence_charge=dependency_charge, assessment_charge=charged))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--family', choices=tuple(PANELS), action='append')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(args.family or PANELS, timing.passive.LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
