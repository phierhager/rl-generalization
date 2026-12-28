"""Propose readout factorizations from ordinary resets and select by protected return."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import gcd
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import causal_readout_return_development as credit
from wide_transfer import command_readout_evidence_development as readout
from wide_transfer.first_disagreement_comparison import protected


RAW, ORDINARY, COUPLED = 'categorical', 'ordinary_hypothesis_bank', 'coupled_diagnostic'
NAMESPACE = 'engineering-ordinary-readout-credit'
FIT, SCREEN, BANK = 48, 6, 4


def proposal_layouts(evidence, observations):
    if not observations or any(type(word) is not int or word < 0 for word in observations):
        return ()
    origin = min(observations)
    lattice = gcd(*(word - origin for word in observations)) or 1
    choices = []
    for _, _, _, stable in evidence:
        ranked = sorted(((width, steps, phase) for width, steps, _ in stable for phase in range(width)),
                        key=lambda field: (field[1] % lattice != 0, -credit.radix_of(field[1])[1], field[2], field[1]))
        choices.append((None, *ranked[:8]))
    layouts = set()
    for selection in product(*choices):
        selected = tuple(sorted({field for field in selection if field is not None}, key=lambda field: field[1]))
        if selected and all(upper[1] % (lower[0] * lower[1]) == 0 for lower, upper in zip(selected[:-1], selected[1:], strict=True)):
            layouts.add(selected)

    def rank(fields):
        return (-len(fields), sum(steps % lattice != 0 for _, steps, _ in fields),
                -credit.radix_of(fields[0][1])[1], sum(phase for _, _, phase in fields), fields)

    valid = []
    for fields in sorted(layouts, key=rank):
        geometry = credit.Geometry(fields, observations)
        if len(geometry.tags) <= 64:
            valid.append(geometry)
        if len(valid) == BANK:
            break
    return tuple(valid)


def actor(geometry, histories, commands, horizon, fallback):
    weights, _ = credit.fit_factored(histories, geometry, None, commands, horizon)
    return credit.FactoredPolicy(geometry, weights, commands, fallback)


def gather(panel, family, law, seed, policies, count, stage):
    def measure(trials, _capability):
        return tuple(tuple(paid for _, paid in trials.gather(credit.DeadlineController(policy), count, stage))
                     for policy in policies)

    return protected(panel, family, law, seed, len(policies) * count, measure)


def compare(identity):
    family, law, draw = identity
    panel = readout.FAMILIES[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    expected, discovery_charge, evidence = readout.independent_checks(identity)
    (histories, commands, fallback, horizon, _, _), training_charge = credit.protected_scout(
        panel, identity, seed, count=FIT, with_witness=False)
    if commands != expected:
        raise ValueError('both protected acquisition streams must expose the same allowed commands')
    observations = {word for values, actions, _ in histories
                    for word, action in zip(values[:len(actions)], actions, strict=True) if action in commands}
    public, baseline = credit.returns.fit_returns(histories, commands, credit.returns.HISTORY, horizon)
    raw = credit.returns.HistoryPolicy(public, baseline, commands, fallback, credit.returns.HISTORY)
    proposals = proposal_layouts(evidence, observations)
    models = tuple(actor(layout, histories, commands, horizon, fallback) for layout in proposals)
    contenders = (raw, *models)
    if models:
        scores, screen_charge = gather(panel, family, law, f'{seed}:screen', contenders, SCREEN, 'ordinary_layout_selection')
        chosen = max(range(len(scores)), key=lambda index: (mean(scores[index]), -index))
    else:
        chosen, screen_charge = 0, 0
    coupled = tuple(readout.compare(identity))
    geometry = credit.geometry_from(coupled, observations)
    paired = actor(geometry, histories, commands, horizon, fallback) if geometry is not None else raw
    policies = raw, contenders[chosen], paired
    comparison_charge = discovery_charge + sum(row['pulse_charge'] for row in coupled)
    floor, ceiling = panel.FAMILIES[family].baseline, panel.ceiling(family, law)
    for arm, policy, charge in zip((RAW, ORDINARY, COUPLED), policies, (0, discovery_charge + screen_charge, comparison_charge), strict=True):
        (paid,), measured = gather(panel, family, law, f'{seed}:fresh-assessment', (policy,), credit.ASSESS, 'layout_credit_assessment')
        fields = policy.geometry.fields if isinstance(policy, credit.FactoredPolicy) else ()
        yield dict(family=family, law=law, draw=draw, arm=arm, layouts=len(proposals), chosen=bool(fields),
                   coincides_with_coupled=bool(fields and geometry is not None and geometry.fields == fields),
                   acquisition_charge=charge, training_charge=training_charge, assessment_charge=measured,
                   gain=(mean(paid) - floor) / (ceiling - floor), raw_loss=min(paid) < floor)


def evaluate(identity):
    return list(compare(identity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cases = product(readout.FAMILIES, credit.LAWS, credit.DRAWS[:1] if args.smoke else credit.DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(evaluate, cases) for row in rows])
