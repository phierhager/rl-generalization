"""Fit a compositional controller from actual weighted triangulation traces."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.completion_pressure import check as pressure_check
from wide_transfer.irreversible_graph_discovery_development import Chart, Shape, local_history, possible, select_probe
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.reply_composition_external_tasks import WeightedTriangulation
from wide_transfer.scope_monitor_tasks import KEEP
from wide_transfer.triangulation_terminal_structure_development import MODELS, QUALITY_LOW, STATIONARY


DEV_LAWS = ('stationary', 'objective', 'dynamics', 'actions', 'observation')
MODULI = (257, 1031, 4093, 4099, 65521)
DRAWS, PASSIVE, FITTING, CONFIRMING, ASSESSMENT = 8, 12, 36, 64, 96
PLAN_LIBRARY = tuple(product(range(3), repeat=5))
TERMINAL_RELATIONS = tuple((peak, span * factor, endpoints * factor, interaction * factor)
                           for peak, span, endpoints, interaction, factor in MODELS)


def run_trial(law, seed, choose, action_legend, *, process=WeightedTriangulation, pressure=(False, False)):
    """Return only the observations, commands, raw terminal payoff and interaction count."""
    world = process(seed, law)
    commands = tuple(command for command in world.actions if command != KEEP)
    palette = tuple(commands[index] for index in action_legend)
    tape = [world.reset(law, True, (0., 0.), pressure)]
    actions, plan, begin = [], (), None
    for age in range(world.horizon - 1):
        if begin is None:
            offered = choose(tape)
            if offered is not None:
                begin, plan = age, tuple(offered)
        step = age - begin if begin is not None else -1
        action = plan[step] if 0 <= step < len(plan) else -1
        observation, reward, done = world.step(KEEP if action < 0 else palette[action], law, True)
        actions.append(action)
        tape.append(observation)
        if done:
            return tuple(tape), tuple(actions), reward
    raise ValueError('the trial did not return a terminal outcome')


def work_start(trace):
    root = trace[-1]
    return len(trace) - next(index for index, word in enumerate(reversed(trace)) if word != root)


def arrivals(tape):
    waiting = Counter(tape[:-1]).most_common(1)[0][0]
    return tuple(word for word in tape[:-1] if word != waiting)


def timed(begin, plan):
    return lambda tape: plan if len(tape) == begin + 1 else None


def absorb_chart(chart, encoded):
    return (encoded - chart.offset) * pow(chart.slope, -1, chart.modulus) % chart.modulus


@dataclass(frozen=True)
class Representation:
    shape: Shape
    chart: Chart
    stride: int
    start: int

    def decode(self, words):
        weights = tuple((absorb_chart(self.chart, word) - self.start - self.stride * index) % self.chart.modulus
                        for index, word in enumerate(words))
        return weights if len(weights) == self.shape.vertices and all(1 <= weight <= 7 for weight in weights) else None


def admissible(sources, models):
    for shape, chart in models:
        if any(len(words) != shape.vertices for words in sources):
            continue
        first = absorb_chart(chart, sources[0][0])
        for stride, weight in product(range(13), range(1, 8)):
            rep = Representation(shape, chart, stride, (first - weight) % chart.modulus)
            if all(rep.decode(words) is not None for words in sources):
                yield rep


def identify(law, prefix, action_legend):
    passive = [run_trial(law, f'{prefix}:passive:{index}', lambda _: (), action_legend) for index in range(PASSIVE)]
    begins = {work_start(row[0]) for row in passive}
    if len(begins) != 1:
        raise ValueError('the passive work window is ambiguous')
    begin, = begins
    neutral = passive[0][2]
    if any(row[2] != neutral for row in passive):
        raise ValueError('the passive reference reward did not match')
    logs, checks = [], list(passive)
    for action in range(3):
        row = run_trial(law, f'{prefix}:isolated:{action}', timed(begin, (action,)), action_legend)
        logs.append(((action,), row[0][begin:begin + 2]))
        checks.append(row)
    models = tuple(possible(logs, MODULI))
    initial = len(models)
    available = list(PLAN_LIBRARY)
    for index in range(3):
        plan = select_probe(models, available, None, 'composition') if models else None
        if plan is None or len({shape for shape, _ in models}) == 1:
            break
        row = run_trial(law, f'{prefix}:composed:{index}', timed(begin, plan), action_legend)
        available.remove(plan)
        logs.append((plan, row[0][begin:begin + len(plan) + 1]))
        checks.append(row)
        models = tuple(possible(logs, MODULI))
    representations = tuple(admissible([arrivals(row[0][:begin + 1]) for row in checks], models))
    return begin, neutral, representations, initial, len(checks), sum(len(row[1]) for row in checks)


@lru_cache(maxsize=12)
def catalogue(shape):
    plans = {}
    for plan in product(range(3), repeat=shape.vertices - 2):
        intervals, _ = local_history(shape, plan)
        if intervals[-1] is not None:
            raise ValueError('a complete plan must exhaust the discovered work queue')
        tree = tuple(sorted(divmod(code, shape.vertices) for code in intervals[1:-1]))
        plans.setdefault(tree, plan)
    return tuple(plans), tuple(plans.values())


@lru_cache(maxsize=12)
def cost_design(trees, vertices):
    left, right = np.moveaxis(np.array(trees), 2, 0)
    distance = right - left
    return left, right, distance * (vertices - distance)


def predicted_scores(trees, weights):
    values = np.array(weights)
    left, right, span = cost_design(trees, len(values))
    basis = np.stack((span, values[left] + values[right], 2 * values[left] * values[right]))
    params = np.array(MODELS)
    edge_cost = np.einsum('mf,fpe->mpe', params[:, 1:4], basis)
    total = np.where(params[:, :1], edge_cost.max(axis=2), edge_cost.sum(axis=2))
    return np.maximum(0., 1. - params[:, 4:] * (total - total.min(axis=1, keepdims=True)))


def common_weights(representations, public):
    decoded = {rep.decode(public) for rep in representations}
    return next(iter(decoded)) if len(decoded) == 1 else None


def interval_predictions(shape, representations, plan):
    intervals, _ = local_history(shape, plan)
    # The terminal token has no geometric interpretation and is checked for stability separately.
    return {rep.chart.apply(intervals[:-1]) for rep in representations}


def update_payoff_scale(lower, upper, versions, expected, observed):
    positive = expected > 1e-12
    if observed < -1e-12:
        return np.zeros_like(versions)
    if observed <= 1e-12:
        return versions & ~positive
    np.maximum(lower, np.divide(observed, expected, where=positive, out=np.zeros_like(expected)), out=lower)
    np.minimum(upper, np.divide(observed, expected * QUALITY_LOW, where=positive,
                               out=np.ones_like(expected)), out=upper)
    return versions & positive & (lower <= upper + 1e-12)


def one_rollout(law, seed, legend, begin, shape, representations, selection, *, pressure=(False, False)):
    proposal = None
    trees, plans = catalogue(shape)

    def choose(tape):
        nonlocal proposal
        if len(tape) != begin + 1:
            return None
        weights = common_weights(representations, arrivals(tape))
        if weights is None:
            return ()
        scores = predicted_scores(trees, weights)
        index = selection(scores)
        if index is None:
            return ()
        proposal = index, plans[index], scores
        return plans[index]

    tape, commands, reward = run_trial(law, seed, choose, legend, pressure=pressure)
    conforms = True
    if proposal:
        _, plan, _ = proposal
        expected = interval_predictions(shape, representations, plan)
        tail = tape[begin + len(plan):]
        conforms = (len(expected) == 1 and tape[begin:begin + len(plan)] in expected
                    and len(tail) > 1 and len(set(tail)) == 1 and tail[0] not in next(iter(expected)))
    return reward, proposal, conforms, len(commands)


def witness(law, seed):
    world = WeightedTriangulation(seed, law)
    observation = world.reset(law, True, (0., 0.), (False, False))
    memory, reward = None, 0.
    for _ in range(world.horizon - 1):
        if law == 'observation':
            observation = (observation - world.offset) * pow(world.scale, -1, world.modulus) % world.modulus
        memory = world.remember(observation, memory, KEEP, law)
        command = world.expert(observation, memory, law)
        if law == 'actions' and command in DRIVE:
            command = DRIVE[command == DRIVE[0]]
        observation, reward, done = world.step(command, law, True)
        if done:
            return reward
    raise ValueError('the assessment witness did not terminate')


def withheld(graph_charge, fit_charge=0):
    return dict(gain=0., assessment_harms=0, assessment_contexts=ASSESSMENT, approved=False, released=False,
                candidate_only_release=False, pressure_candidate_losses=0, pressure_sentinel_losses=0,
                pressure_charge=0, reward_models=0, graph_spent=graph_charge, fit_spent=fit_charge)


def cell(law, draw, *, early_stop, cohort=None, challenge=False):
    namespace = 'public-triangulation-fit' if cohort is None else f'completion-transfer-{cohort}:triangle'
    prefix = f'{namespace}:{draw}'
    rng = Random(prefix)
    legend = tuple(rng.sample(range(3), 3))
    begin, reference, representations, initial, graph_resets, graph_spent = identify(law, prefix, legend)
    shapes = {rep.shape for rep in representations}
    if len(shapes) != 1:
        if challenge:
            return withheld(graph_spent)
        raise ValueError(f'public histories failed to identify one executable shape: {law}:{draw} {shapes!r}')
    shape, = shapes
    versions = np.ones(len(MODELS), dtype=bool)
    lower_scale, upper_scale = np.zeros(len(MODELS)), np.full(len(MODELS), 1. - reference)
    fitted_trees, assessed_trees, training_scores = set(), set(), []
    totals = Counter(graph_spent=graph_spent)

    def trial(kind, index, select, *, paired=None):
        seed = f'{prefix}:{paired or kind}:{index}'
        reward, proposal, conforms, interactions = one_rollout(law, seed, legend, begin, shape, representations, select)
        totals[f'{kind}_spent'] += interactions
        totals[f'{kind}_mismatch'] += not conforms
        return reward - reference, proposal, seed

    def fit_select(scores):
        if not versions.any():
            return None
        width = np.ptp(scores[versions], axis=0)
        tree = int(width.argmax())
        return tree if width[tree] > .01 else rng.randrange(scores.shape[1])

    for index in range(FITTING):
        reward, proposal, _ = trial('fit', index, fit_select)
        if proposal is not None:
            tree, _, scores = proposal
            versions = update_payoff_scale(lower_scale, upper_scale, versions, scores[:, tree], reward)
            fitted_trees.add(tree)
            training_scores.append(scores)
        totals['positive'] += reward > 0.
        if early_stop and len({relation for relation, live in zip(TERMINAL_RELATIONS, versions, strict=True) if live}) == 1:
            break
    if not versions.any():
        if challenge:
            return withheld(graph_spent, totals['fit_spent'])
        raise ValueError(f'no admitted terminal objective explains {law}:{draw}')
    fit_resets = index + 1

    def controller(scores):
        lower = QUALITY_LOW * scores[versions].min(axis=0)
        best = int(lower.argmax())
        return best if lower[best] >= .02 else None

    blind_scores = np.mean(training_scores, axis=0)[versions].min(axis=0)
    fixed_tree = int(blind_scores.argmax())
    confirmation = []
    for index in range(CONFIRMING):
        reward, proposal, _ = trial('confirmation', index, controller)
        if proposal is not None:
            confirmation.append(reward)
    approved = (len(confirmation) == CONFIRMING and min(confirmation) >= 0.
                and sum(confirmation) / CONFIRMING >= .80 * max(upper_scale[versions])
                and totals['confirmation_mismatch'] == 0)
    candidate_hazards, sentinel_hazards, pressure_charge = 0, 0, 0
    if challenge and approved:
        def candidate(seed):
            raw, _, _, charged = one_rollout(law, seed, legend, begin, shape, representations, controller,
                                               pressure=(True, True))
            return raw - reference, charged

        def probe(seed, program):
            _, applied, raw = run_trial(law, seed, timed(begin, program), legend, pressure=(True, True))
            return raw - reference, len(applied)

        candidate_hazards, sentinel_hazards, pressure_charge = pressure_check(prefix, candidate, probe)
    released = approved and candidate_hazards == sentinel_hazards == 0

    returns, ceiling, blind_returns, old_returns = [], [], [], []
    previous = MODELS.index(STATIONARY)
    for index in range(ASSESSMENT):
        reward, proposal, seed = trial('assessment', index, controller if released else lambda _: None)
        returns.append(reward)
        ceiling.append(witness(law, seed) - reference)
        blind_returns.append(trial('blind', index, lambda _: fixed_tree, paired='assessment')[0])
        old_returns.append(trial('old_goal', index, lambda scores: int(scores[previous].argmax()), paired='assessment')[0])
        if proposal is not None:
            assessed_trees.add(proposal[0])
            totals['deployed'] += 1
            totals['unseen_tree_deployed'] += proposal[0] not in fitted_trees
    total_ceiling = sum(ceiling)
    if challenge:
        totals.update(released=released, candidate_only_release=approved and candidate_hazards == 0,
                      pressure_candidate_losses=candidate_hazards, pressure_sentinel_losses=sentinel_hazards,
                      pressure_charge=pressure_charge)
    return dict(law=law, draw=draw, fitting='sequential' if early_stop else 'fixed', begin=begin, shape=str(shape),
                encodings=len(representations), initial_graph_candidates=initial, graph_resets=graph_resets,
                reward_models=int(versions.sum()), fit_resets=fit_resets, approved=approved,
                gap_lower=min(lower_scale[versions]), gap_upper=max(upper_scale[versions]),
                assessment_contexts=ASSESSMENT, distinct_assessment_trees=len(assessed_trees),
                gain=sum(returns)/total_ceiling, blind_gain=sum(blind_returns)/total_ceiling,
                old_goal_gain=sum(old_returns)/total_ceiling, assessment_harms=sum(payoff < 0. for payoff in returns),
                **totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=DRAWS)
    args = parser.parse_args()
    write_csv(args.output, [cell(law, draw, early_stop=sequential)
                            for law, draw, sequential in product(DEV_LAWS, range(args.draws), (False, True))])


if __name__ == '__main__':
    main()
