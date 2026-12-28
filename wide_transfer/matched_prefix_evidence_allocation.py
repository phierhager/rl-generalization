"""Use the first protected policy comparison without adding fitting resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import protected_history_policy_refinement as study
from wide_transfer.panel import REGIMES


NAMESPACE = 'disclosed-matched-prefix-evidence-allocation'
MIN_EFFECT = .05
model = study.model


def interaction_charge(data):
    return sum(len(commands) + 1 for _, commands, _ in data)


def evaluate(identity):
    family, law, draw = identity
    panel = study.prior.PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    gather = model.feedback.gather
    captured = {}
    include = frozenset(f'{seed}:{label}' for label in ('scout', 'initial', 'extra', 'probe:0', 'probe:1'))

    def remember(design, name, condition, stream, count, make):
        result = gather(design, name, condition, stream, count, make)
        if stream in include:
            if stream in captured:
                raise ValueError('require independent reset streams for each evidence stage')
            captured[stream] = result
        return result

    with patch.object(study, 'NAMESPACE', NAMESPACE), patch.object(model.feedback, 'gather', remember):
        rows = {row['arm']: row for row in study.evaluate(identity)}
    original, direct = rows[study.TERMINAL], rows[study.DIRECT]
    if any(row['scope'] or row['gain'] is None for row in (original, direct)):
        raise ValueError('require the complete protected comparisons')

    fewer, budget_charge, prefix_lift = original['gain'], original['fitting_charge'], None
    adapted = original
    if f'{seed}:probe:1' in captured:
        scout, initial, extra, incumbent, edited = (captured[f'{seed}:{key}'] for key in
                                                     ('scout', 'initial', 'extra', 'probe:0', 'probe:1'))
        if any(record[3] for record in (scout, initial, extra, incumbent, edited)):
            raise ValueError('all prefix and fitting evidence must pass the protection checks')
        used = len(incumbent[0]) + len(edited[0])
        if used != 2 * study.SCREEN or len(extra[0]) != study.ADDITIONAL:
            raise ValueError('reserve the same full 24-reset follow-up in each arm')
        random = extra[0][:study.ADDITIONAL-used]
        data = scout[0] + initial[0] + random
        vocabulary, coefficients = model.fit_returns(data, extra[1], model.HISTORY, panel.FAMILIES[family].horizon)

        def candidate(_, fallback):
            return study.LocalSubstitution(vocabulary, coefficients, extra[1], fallback, model.HISTORY, None)

        tested, _, assessed, invalid = gather(panel, family, law, f'{seed}:assessment', model.ASSESS, candidate)
        if invalid or len(tested) != model.ASSESS:
            raise ValueError('require independent assessment of the selected terminal allocation')
        fewer = mean(value for _, _, value in tested)
        budget_charge = scout[2] + initial[2] + interaction_charge(random) + incumbent[2] + edited[2]
        prefix_lift = mean(item[2] for item in edited[0]) - mean(item[2] for item in incumbent[0])
        adapted = direct if prefix_lift >= MIN_EFFECT else dict(original, gain=fewer, fitting_charge=budget_charge,
                                                                assessment_charge=assessed)
    best = max(original['gain'], direct['gain'], fewer)
    chosen = 'direct' if adapted is direct else 'shorter_terminal' if prefix_lift is not None else 'terminal'
    return dict(family=family, law=law, draw=draw, prefix_lift=prefix_lift, choice=chosen,
                terminal_gain=original['gain'], direct_gain=direct['gain'], shorter_gain=fewer,
                adaptive_gain=adapted['gain'], terminal_regret=best-original['gain'], direct_regret=best-direct['gain'],
                shorter_regret=best-fewer, adaptive_regret=best-adapted['gain'],
                terminal_charge=original['fitting_charge'], direct_charge=direct['fitting_charge'],
                shorter_charge=budget_charge, adaptive_charge=adapted['fitting_charge'],
                adaptive_assessment_charge=adapted['assessment_charge'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = product(study.cues.FAMILIES, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, list(workers.map(evaluate, roster)))
