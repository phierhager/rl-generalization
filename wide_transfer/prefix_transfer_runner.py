"""Frozen held-out evaluation of common-prefix policy comparisons."""

from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import paired_event_return_study as previous
from wide_transfer import randomized_prefix_comparison as development
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial


CONSTANT, CONTEXTUAL = ARMS = 'constant', 'contextual'
SHARDS, ENGINEERING = 4, 2287999
DRAWS = tuple(range(2288000, 2288512))
NAMESPACE = 'held-out-randomized-prefix-comparison'
PRIMARY, TAIL, MATERIAL = 16, .001, .05
harness = previous.harness


def compare(design, identity):
    family, law, draw = identity
    base = dict(family=family, task=family, law=law, draw=draw)
    if not design.FAMILIES[family].qualified:
        return dict(base, arms={arm: dict(refused=True, spent=0, scope=False, gain=0.) for arm in ARMS})
    measured = development.evaluate_on(design, identity, NAMESPACE, details=True)
    if len(measured) != len(development.BUDGETS):
        raise ValueError('provide each registered protected comparison budget')
    common = dict(refused=False, scope=False, fitting_charge=measured[0]['fitting_charge'])
    if not measured[0]['fitted']:
        return dict(base, arms={arm: dict(common, fitted=False, gain=0.) for arm in ARMS})
    results = {}
    for arm in ARMS:
        scores = [dict(budget=row['comparisons'], estimate=row[arm], variance=row[f'{arm}_variance'],
                       gain=row['joint_gain'] if row[arm] > 0. else row['additive_gain']) for row in measured]
        primary, = [item for item in scores if item['budget'] == PRIMARY]
        results[arm] = dict(common, fitted=True, gain=primary['gain'], reports=scores,
                            target=measured[0]['direction'], ceiling=max(measured[0]['joint_gain'], measured[0]['additive_gain']),
                            assessed=measured[0]['assessed'], measured=measured[0]['measured'])
    return dict(base, arms=results)


def cell(rows, arm):
    items = [row['arms'][arm] for row in rows]
    base = dict(family=rows[0]['family'], law=rows[0]['law'], arm=arm, draws=len(items),
                refused=sum(item['refused'] for item in items), scope=sum(item['scope'] for item in items))
    usable = [(item, row['arms'][CONSTANT]) for item, row in zip(items, rows, strict=True) if item.get('fitted')]
    outcome = dict(base, fitted=len(usable), offered_gain=mean(item['gain'] for item in items),
                   ceiling_gain=sum(item['ceiling'] for item, _ in usable) / len(items),
                   mean_fitting_charge=mean(item.get('fitting_charge', 0) for item in items))
    for index, budget in enumerate(development.BUDGETS):
        reports = [(item['reports'][index], item['target'], control['reports'][index]) for item, control in usable]
        if any(report['budget'] != budget or companion['budget'] != budget for report, _, companion in reports):
            raise ValueError('compare the same randomized prefixes at every budget')
        errors = [(report['estimate'] - target) ** 2 for report, target, _ in reports]
        alternatives = [(control['estimate'] - target) ** 2 for _, target, control in reports]
        robust = [(report, target) for report, target, _ in reports if abs(target) >= MATERIAL]
        wins = sum(error < control for error, control in zip(errors, alternatives, strict=True))
        outcome.update({f'mse_{budget}': mean(errors) if errors else None,
                        f'variance_{budget}': mean(report['variance'] for report, _, _ in reports) if reports else None,
                        f'wins_{budget}': wins,
                        f'win_lower_{budget}': 1 - upper_binomial(len(usable) - wins, len(usable), TAIL) if usable else None,
                        f'material_{budget}': len(robust),
                        f'wrong_{budget}': sum(report['estimate'] * target <= 0. for report, target in robust),
                        f'gain_{budget}': sum(report['gain'] for report, _, _ in reports) / len(items)})
    return outcome


def verdict(design, cells):
    indexed = {(row['family'], row['law'], row['arm']): row for row in cells}
    expected = {(family, law, arm) for family in design.FAMILIES for law in design.regimes(family) for arm in ARMS}
    if len(cells) != len(indexed) or set(indexed) != expected:
        raise ValueError('require a paired result in every ordinary and adverse condition')
    nominated = [(indexed[family, law, CONTEXTUAL], indexed[family, law, CONSTANT])
                 for family, law in design.NOMINATIONS.items()]
    fitted = [(indexed[family, law, CONTEXTUAL], indexed[family, law, CONSTANT])
              for family, law, arm in indexed if arm == CONTEXTUAL and law in REGIMES
              and indexed[family, law, arm]['fitted']]
    mse, material, wrong = f'mse_{PRIMARY}', f'material_{PRIMARY}', f'wrong_{PRIMARY}'
    supported = [new['family'] for new, old in nominated
                 if new['fitted'] >= new['draws'] / 2 and new[material] >= 128 and new[mse] <= .85 * old[mse]
                 and new[f'win_lower_{PRIMARY}'] > .50]
    constant_error = sum(old['fitted'] * old[mse] for _, old in fitted)
    contextual_error = sum(new['fitted'] * new[mse] for new, _ in fitted)
    lift = 1. - contextual_error / constant_error if constant_error > 0. else None
    gates = dict(cross_family=len(supported) >= 2, pooled_error=lift is not None and lift >= .15,
                 sign_preservation=all(new[wrong] <= old[wrong] + .05 * new[material] for new, old in nominated
                                       if new[material] >= 128), scope=all(row['scope'] == 0 for row in cells),
                 refusal=all(row['draws'] == row['refused'] for row in cells if row['family'] == design.REFUSAL))
    return dict(gates=gates, passed=all(gates.values()), supported=supported, pooled_relative_mse_lift=lift,
                fitted_ordinary=sum(new['fitted'] for new, _ in fitted))


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=design.compare)
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=cell, verdict=lambda cells: verdict(design, cells))
