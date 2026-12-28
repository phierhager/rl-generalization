"""Screen clock-based replacements of a source policy under a changed law."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import action_time_contrast_development as timing
from wide_transfer import learned_decision_time_development as fitted
from wide_transfer import sparse_terminal_time_development as terminal


NAMESPACE = 'disclosed-temporal-policy-repair'
SCREEN, VERIFY, MIN_SCREEN_GAIN = 2, 16, .01


def nominees(run, design, family, law, seed):
    words, actions, commands, period, horizon, scout_charge = timing.scout(design, family, law, seed)
    activity, response = timing.contrasts(words, actions, commands, period)
    points = horizon - max(timing.LAGS) + 1
    activity = np.pad(activity, (0, points - len(activity)))
    response = np.pad(response, (0, points - len(response)))
    grid = np.rint(np.linspace(0, points - 1, timing.MOMENTS)).astype(int)
    ordered = dict(evenly_spaced=grid, observation_activity=np.argsort(-activity, kind='stable'),
                   randomized_action_response=np.argsort(-response, kind='stable'))
    results = np.empty((2, terminal.FOLD_SIZE))
    baseline_charge = 0
    for fold, repeat in product(range(2), range(terminal.FOLD_SIZE)):
        records, _, charged, _ = run(f'{seed}:train:{fold}:{repeat}', 1)
        results[fold, repeat] = records[0][1]
        baseline_charge += charged
    effects, charged, _, _ = terminal.terminal_ranks(run, seed, commands, results, points, 2)
    return_order = sorted(range(points), key=lambda age: (-effects[age], min(abs(age - point) for point in grid), age))
    ordered['sparse_terminal_return'] = return_order
    mixed = zip(ordered['observation_activity'], ordered['randomized_action_response'], return_order, strict=True)
    ordered['mixed_evidence'] = tuple(age for same_rank in mixed for age in same_rank)
    return ordered, commands, dict(evenly_spaced=0, observation_activity=scout_charge,
                                   randomized_action_response=scout_charge,
                                   sparse_terminal_return=baseline_charge + charged,
                                   mixed_evidence=scout_charge + baseline_charge + charged)


def compare_law(design, family, law, draw, seed, build, mode):
    def run(phase, count, intervention=None):
        return fitted.evaluate(design, family, law, phase, build, count, intervention)

    ordered, commands, acquisition = nominees(run, design, family, law, seed)
    screen_seed, verify_seed = f'{seed}:screen', f'{seed}:holdback'
    archive_screen, _, screen_charge, _ = run(screen_seed, SCREEN)
    archive, _, archive_charge, _ = run(verify_seed, VERIFY)
    archive_gain = tuple(gain for _, gain in archive)
    screened, assessed, output = {}, {None: (archive_gain, archive_charge)}, []
    for arm, ranking in ordered.items():
        best, candidates, paid = None, [], screen_charge
        for age, length in product(timing.spaced(ranking), (1, 4)):
            key = age, length
            edit = partial(timing.Intervention, position=age, length=length, commands=commands)
            if key not in screened:
                rows, _, charged, _ = run(screen_seed, SCREEN, edit)
                uplift = tuple(new - old for (_, new), (_, old) in zip(rows, archive_screen, strict=True))
                screened[key] = uplift, charged
            uplift, charged = screened[key]
            paid += charged
            if min(uplift) >= MIN_SCREEN_GAIN:
                candidates.append((mean(uplift), -age, -length))
        if candidates:
            _, age, length = max(candidates)
            best = -age, -length
            if best not in assessed:
                edit = partial(timing.Intervention, position=best[0], length=best[1], commands=commands)
                rows, _, charged, _ = run(verify_seed, VERIFY, edit)
                assessed[best] = tuple(raw for _, raw in rows), charged
        gains, validation_charge = assessed[best]
        differences = [new - old for new, old in zip(gains, archive_gain, strict=True)]
        output.append(dict(family=family, law=law, draw=draw, policy_mode=mode, arm=arm,
                           selected=bool(best), selected_age=best[0] if best else '',
                           selected_length=best[1] if best else '', eligible=len(candidates),
                           archive_gain=mean(archive_gain), checked_gain=mean(gains), uplift=mean(differences),
                           below_archive=sum(item < 0 for item in differences), rank_charge=acquisition[arm],
                           screen_charge=paid, assessment_charge=archive_charge + validation_charge if best else archive_charge))
    return output


def compare(identity):
    family, draw = identity
    design = fitted.PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    build, mode = fitted.fit(design, family, 'stationary', f'{seed}:archived-fit')
    return [row for law in timing.passive.LAWS for row in compare_law(design, family, law, draw, seed, build, mode)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(fitted.PANELS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
