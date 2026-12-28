"""Use protected payoff evidence to rank a bounded bank of observationally plausible decodings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from heapq import heappop, heappush
from importlib import import_module
from itertools import count
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from confirmatory.study import write_csv
from wide_transfer import observation_binding_composition_development as composition


binding, fitted, model, protected = composition.binding, composition.fitted, composition.model, composition.protected
FRESH, PARTIAL, GEOMETRY, PAYOFF, CHECKED = ARMS = (
    'fresh_return_fit', 'partial_composition', 'minimum_profile_distance',
    'return_ranked_binding', 'checked_return_ranked_binding')
NAMESPACE = 'disclosed-return-ranked-observation-binding'
BANK, MAX_EXCESS, ADVANTAGE = 24, .22, .05


def profile_assignments(source, current):
    """Enumerate a bounded prefix of one-to-one assignments in increasing profile distance."""
    old_words, new_words = tuple(source), tuple(current)
    if len(old_words) != len(new_words) or len(old_words) < 2:
        return ()
    costs = np.array([[binding.distance(source[old], current[new]) for old in old_words] for new in new_words])
    queue, serial = [], count()

    def add(prefix, excluded):
        allowed = costs.copy()
        for row, column in excluded:
            allowed[row, column] = np.inf
        for row, column in enumerate(prefix):
            allowed[row] = np.inf
            allowed[row, column] = costs[row, column]
        try:
            rows, columns = linear_sum_assignment(allowed)
        except ValueError:  # A branch can require conflicting readings.
            return
        heappush(queue, (allowed[rows, columns].sum(), next(serial), tuple(columns), prefix, excluded))

    add((), ())
    threshold = queue[0][0] + MAX_EXCESS
    bank = []
    while queue and len(bank) < BANK:
        cost, _, columns, prefix, excluded = heappop(queue)
        if cost > threshold:
            break
        bank.append((cost, dict(zip(new_words, (old_words[column] for column in columns), strict=True))))
        for row in range(len(prefix), len(columns)):
            add(columns[:row], (*excluded, (row, columns[row])))
    return bank


def episode_design(data, public, commands, horizon):
    """Cache the policy features and centered commands for each complete protected episode."""
    contrasts = np.eye(len(commands)) - 1. / len(commands)
    indices = {command: index for index, command in enumerate(commands)}
    rows = []
    for words, actions, _ in data:
        traces = public.zero
        matrix = np.zeros((public.features(0, traces, model.HISTORY).size, len(commands)))
        for reading, command in zip(words[:len(actions)], actions, strict=True):
            word = public.word(reading)
            if command in indices:
                matrix += public.features(word, traces, model.HISTORY)[:, None] * contrasts[indices[command]]
            traces = public.update(traces, word)
        rows.append(matrix / horizon)
    return np.asarray(rows)


def leave_one_out_error(scores, outcomes):
    """Predict each outcome with calibration fitted on the other episodes."""
    n = len(outcomes) - 1
    average_x = (scores.sum() - scores) / n
    average_y = (outcomes.sum() - outcomes) / n
    cross = scores @ outcomes - scores * outcomes - n * average_x * average_y
    variance = scores @ scores - scores**2 - n * average_x**2
    slope = np.maximum(cross / (np.maximum(variance, 0.) + model.PENALTY), 0.)
    return float(np.mean((average_y + slope * (scores - average_x) - outcomes)**2))


def rank(bank, old_fit, fresh_features, data, commands, horizon):
    public, weights = old_fit
    tensors = episode_design(data, fresh_features, commands, horizon)
    outcomes = np.array([payout for _, _, payout in data])
    n_old = public.unknown + 1
    ranked = []
    for cost, mapping in bank:
        codes = np.array([public.word(mapping.get(word)) for word in fresh_features.labels] + [public.unknown])
        indices = np.concatenate(([0], *(1 + block * n_old + codes for block in range(len(model.DECAY) + 1))))
        aligned = weights[indices]
        scores = np.einsum('etc,tc->e', tensors, aligned)
        ranked.append((leave_one_out_error(scores, outcomes), cost, mapping))
    return min(ranked, key=lambda item: item[:2]), ranked[0][0]


def evaluate(case):
    design_name, (family, law, draw) = case
    design = import_module(design_name)
    base = dict(family=family, law=law, draw=draw)
    if not design.FAMILIES[family].qualified:
        return [dict(base, arm=arm, refused=True, fit_charge=0, screen_charge=0, assessment_charge=0) for arm in ARMS]
    seed = f'{NAMESPACE}:{family}:{draw}'

    def logs(regime, label, amount):
        def gather(trials, capability):
            reference = design.reference(trials.world)
            commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
            exploration = binding.exploration.Repeated(commands, reference.fallback, f'{seed}:{label}:assignments')
            return fitted.histories(trials.gather(fitted.DeadlineController(exploration), amount, label)), commands, reference, trials.span - 1

        return protected(design, family, regime, f'{seed}:{label}', amount, gather)

    (archive, commands, _, horizon), source_charge = logs('stationary', 'archive', binding.ARCHIVE)
    (fresh, current_commands, reference, current_horizon), fit_charge = logs(law, 'fit', binding.CURRENT)
    if (commands, horizon) != (current_commands, current_horizon):
        raise ValueError('transport requires a common command and decision-time interface')
    old_fit = model.fit_returns(archive, commands, model.HISTORY, horizon)
    new_fit = model.fit_returns(fresh, commands, model.HISTORY, horizon)
    source = binding.profiles(archive, commands, horizon, old_fit[0].labels)
    recent = binding.profiles(fresh, commands, horizon, new_fit[0].labels)
    bank = profile_assignments(source, recent)
    baseline = binding.controller(new_fit, commands, reference)
    closest, selected = {}, {}
    rank_error, closest_error = None, None
    if bank:
        closest = bank[0][1]
        (rank_error, _, selected), closest_error = rank(bank, old_fit, new_fit[0], fresh, commands, horizon)
    folds = [binding.identify(binding.profiles(archive[fold::2], commands, horizon, old_fit[0].labels),
                              binding.profiles(fresh[fold::2], commands, horizon)) for fold in (0, 1)]
    matched = {word: old for word, old in folds[0].items() if folds[1].get(word) == old}
    if not any(word != old for word, old in matched.items()):
        matched = {}
    if matched:
        transported = binding.controller(old_fit, commands, reference, matched)
        partial = fitted.DeadlineController(composition.Composition(transported, baseline, matched))
    else:
        partial = baseline
    mappings = {FRESH: {}, PARTIAL: matched, GEOMETRY: closest, PAYOFF: selected}
    controls = {FRESH: baseline, PARTIAL: partial,
                GEOMETRY: binding.controller(old_fit, commands, reference, closest) if closest else baseline,
                PAYOFF: binding.controller(old_fit, commands, reference, selected) if selected else baseline}
    floor = design.FAMILIES[family].baseline
    width = design.ceiling(family, law) - floor

    def assessment(policy, label, resets):
        def run(trials, _capability):
            return mean(payout for _, payout in trials.gather(policy, resets, label))

        return protected(design, family, law, f'{seed}:{label}', resets, run)

    half = binding.SCREEN // 2
    if selected:
        incumbent_screen, charge_a = assessment(partial, 'paired_screen', half)
        archive_screen, charge_b = assessment(controls[PAYOFF], 'paired_screen', half)
        use_archive = archive_screen >= incumbent_screen + ADVANTAGE * (1. - floor)
        chosen, score = (PAYOFF, archive_screen) if use_archive else (PARTIAL, incumbent_screen)
        screen_charge = charge_a + charge_b
    else:
        chosen = PARTIAL
        score, screen_charge = assessment(partial, 'screen', binding.SCREEN)
    controls[CHECKED], mappings[CHECKED] = controls[chosen], mappings[chosen]
    truth = composition.true_binding(design.TASKS[family], law, old_fit[0].labels)
    best_coverage = None if truth is None else max((sum(truth.get(word) == label for word, label in mapping.items())
                                                     for _, mapping in bank), default=0)
    rows = []
    for arm, policy in controls.items():
        screened, charged = (score, screen_charge) if arm == CHECKED else assessment(policy, 'screen', binding.SCREEN)
        approval = screened >= floor + binding.SCREEN_GAIN * (1. - floor)
        result, assessed = assessment(policy, 'independent_assessment', binding.ASSESS)
        gain = (result - floor) / width
        used = mappings[arm]
        correctness = None if truth is None or not used else sum(truth.get(word) == label for word, label in used.items())
        rows.append(dict(base, arm=arm, refused=False, scope_failure=False, nominations=len(bank), bound=bool(used),
                         policy=chosen if arm == CHECKED else arm,
                         changed_assignment=selected != closest, rank_error=rank_error, profile_rank_error=closest_error,
                         bank_correct_readouts=best_coverage, archive_vocabulary=len(old_fit[0].labels),
                         supported_readouts=len(used),
                         correct_readouts=correctness, passed=approval, gain=gain, offered_gain=gain if approval else 0.,
                         source_charge=source_charge, fit_charge=fit_charge, screen_charge=charged, assessment_charge=assessed))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, composition.cases(args.first_draw, args.draws)) for row in group])
