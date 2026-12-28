"""Recover an archived history policy by checking observation correspondences."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from confirmatory.study import write_csv
from wide_transfer import first_disagreement_comparison as comparison
from wide_transfer import repeated_history_assignment_development as exploration
from wide_transfer.paired_event_live_development import ReferenceRoute


COLD, REUSE = ARMS = 'refit_current_return', 'checked_observation_binding'
NAMESPACE = 'disclosed-transportable-observation-binding'
ARCHIVE, CURRENT, SCREEN, ASSESS = 72, 16, 6, 96
TIME_BANDS, MAX_TARGET_WORDS = 16, 24
UNMATCHED_COST, SEPARATION, SCREEN_GAIN = .22, .024, .10
model, fitted = comparison.model, comparison.fitted


def profiles(histories, commands, horizon, vocabulary=None):
    """Summarize where a public token appears and how protected commands preserve it."""
    episodes, occurrences = Counter(), Counter()
    ages = defaultdict(lambda: np.zeros(TIME_BANDS))
    action_index = {command: index for index, command in enumerate(commands)}
    visits = defaultdict(lambda: np.zeros(len(commands)))
    repeats = defaultdict(lambda: np.zeros(len(commands)))
    for words, actions, _ in histories:
        seen = words[:len(actions)]
        episodes.update(set(seen))
        occurrences.update(seen)
        for age, (word, command, after) in enumerate(zip(seen, actions, words[1:], strict=True)):
            ages[word][min(TIME_BANDS - 1, age * TIME_BANDS // horizon)] += 1
            if command in action_index:
                index = action_index[command]
                visits[word][index] += 1
                repeats[word][index] += word == after
    labels = tuple(vocabulary) if vocabulary is not None else tuple(word for word, _ in occurrences.most_common(MAX_TARGET_WORDS))
    return {word: (episodes[word] / len(histories), occurrences[word] / (len(histories) * horizon),
                   ages[word] / occurrences[word], (repeats[word] + .5) / (visits[word] + 1.))
            for word in labels if episodes[word] >= max(3, len(histories) / 4)}


def distance(source, target):
    frequency, occupancy, timing, persistence = source
    new_frequency, new_occupancy, new_timing, new_persistence = target
    timing_error = .5 * ((np.sqrt(timing) - np.sqrt(new_timing)) ** 2).sum()
    return (.20 * abs(frequency - new_frequency) + .15 * abs(occupancy - new_occupancy)
            + .55 * timing_error + .10 * np.abs(persistence - new_persistence).mean())


def identify(source, target):
    """Keep correspondences separated from the best assignment without each match."""
    prior, current = tuple(source), tuple(target)
    if not prior or not current:
        return {}
    cost = np.full((len(prior), len(current) + len(prior)), UNMATCHED_COST)
    cost[:, :len(current)] = [[distance(source[old], target[new]) for new in current] for old in prior]
    rows, columns = linear_sum_assignment(cost)
    optimal = cost[rows, columns].sum()
    aligned = {}
    for row, column in zip(rows, columns, strict=True):
        if column < len(current) and cost[row, column] < UNMATCHED_COST:
            counterfactual = cost.copy()
            counterfactual[row, column] = 1. + cost.sum()
            other_rows, other_columns = linear_sum_assignment(counterfactual)
            if counterfactual[other_rows, other_columns].sum() - optimal >= SEPARATION:
                aligned[current[column]] = prior[row]
    return aligned


class BoundHistory(fitted.CheckedPolicy):
    def __init__(self, public, weights, commands, fallback, mapping):
        super().__init__(public, weights, commands, fallback, model.HISTORY)
        self.mapping = mapping

    def decode(self, observation):
        word = model.unwrap(observation)
        return word if self.mapping is None else self.mapping.get(word)

    def start(self, observation):
        return super().start(self.decode(observation))

    def advance(self, state, action, observation):
        return super().advance(state, action, self.decode(observation))


def controller(fit, commands, reference, mapping=None):
    features, weights = fit
    local = BoundHistory(features, weights, commands, reference.fallback, mapping)
    wrapper = ReferenceRoute(local, reference, lambda state: state[0] != features.unknown)
    return fitted.DeadlineController(wrapper)


def evaluate_on(design, identity):
    family, law, draw = identity
    base = dict(family=family, law=law, draw=draw)
    if not design.FAMILIES[family].qualified:
        return [dict(base, arm=arm, refused=True, repair_charge=0, screen_charge=0, assessment_charge=0) for arm in ARMS]
    seed = f'{NAMESPACE}:{family}:{draw}'

    def scout(trials, capability, count, label):
        reference = design.reference(trials.world)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        logger = fitted.DeadlineController(exploration.Repeated(commands, reference.fallback, f'{seed}:{label}:commands'))
        data = fitted.histories(trials.gather(logger, count, label))
        return data, commands, reference, trials.span - 1

    archived, archive_charge = comparison.protected(design, family, 'stationary', f'{seed}:archive', ARCHIVE,
                                                      lambda trials, capability: scout(trials, capability, ARCHIVE, 'archive'))
    current, repair_charge = comparison.protected(design, family, law, f'{seed}:current', CURRENT,
                                                     lambda trials, capability: scout(trials, capability, CURRENT, 'current'))
    logged, commands, source_reference, horizon = archived
    new_logs, new_commands, reference, new_horizon = current
    if (commands, horizon) != (new_commands, new_horizon):
        raise ValueError('observation binding needs an intact public command and horizon interface')
    source_fit = model.fit_returns(logged, commands, model.HISTORY, horizon)
    fresh_fit = model.fit_returns(new_logs, commands, model.HISTORY, horizon)
    vocabulary = source_fit[0].labels
    bindings = [identify(profiles(logged[cohort::2], commands, horizon, vocabulary),
                         profiles(new_logs[cohort::2], commands, horizon)) for cohort in (0, 1)]
    mapping = {new: old for new, old in bindings[0].items() if bindings[1].get(new) == old}
    rebound = any(new != old for new, old in mapping.items())
    cold = controller(fresh_fit, commands, reference)
    reuse = controller(source_fit, commands, reference, mapping) if rebound else cold
    archived_policy = controller(source_fit, commands, source_reference)
    coverage = [word in mapping for words, actions, _ in new_logs for word in words[:len(actions)]]

    def payout(policy, evaluation_law, suffix, count):
        def execute(trials, _capability):
            checked = trials.gather(policy, count, suffix)
            if len(checked) != count:
                raise ValueError('policy scoring needs the complete protected cohort')
            return mean(raw for _, raw in checked)

        return comparison.protected(design, family, evaluation_law, f'{seed}:{suffix}', count, execute)

    floor = design.FAMILIES[family].baseline
    old_return, old_charge = payout(archived_policy, 'stationary', 'archived_policy_assessment', ASSESS)
    output = []
    for arm, policy in zip(ARMS, (cold, reuse), strict=True):
        direct, screen_charge = payout(policy, law, 'independent_repair_screen', SCREEN)
        passed = direct >= floor + SCREEN_GAIN * (1. - floor)
        value, assessed = payout(policy, law, 'independent_repair_assessment', ASSESS)
        width = design.ceiling(family, law) - floor
        gain = (value - floor) / width
        output.append(dict(base, arm=arm, refused=False, rebound=bool(rebound and arm == REUSE),
                           binding_pairs=len(mapping), binding_nonidentity=sum(new != old for new, old in mapping.items()),
                           binding_coverage=mean(coverage), passed=passed, scope_failure=False,
                           archive_charge=archive_charge, repair_charge=repair_charge, screen_charge=screen_charge,
                           archive_assessment_charge=old_charge, assessment_charge=assessed,
                           archive_gain=(old_return - floor) / (design.ceiling(family, 'stationary') - floor),
                           tested_gain=gain, offered_gain=gain if passed else 0.))
    return output


def cases(first_draw, draws):
    from wide_transfer import prefix_comparison_transfer_external as recent
    from wide_transfer import public_cue_transfer_external_panel as earlier

    laws = 'stationary', 'observation', 'dynamics', 'objective', 'actions', 'aliased', 'misdirected'
    for design, families in ((recent, (*recent.NOMINATIONS, recent.REFUSAL)),
                             (earlier, (earlier.tasks.TOMOGRAPHY, earlier.tasks.VANE))):
        for family in families:
            for law, draw in product(design.regimes(family) if family == design.REFUSAL else laws,
                                     range(first_draw, first_draw + draws)):
                yield design.__name__, (family, law, draw)


def evaluate(case):
    design, identity = case
    return evaluate_on(import_module(design), identity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases(args.first_draw, args.draws)) for row in group])
