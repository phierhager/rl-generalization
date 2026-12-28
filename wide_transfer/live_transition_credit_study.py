"""Qualify authenticated transition feedback on independently registered environments."""

import argparse
from functools import partial
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_transition_credit as learner
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.live_transition_credit_evaluation import PHASES
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_replication_evaluation import NOMINATED_LAWS
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.study import upper_binomial


NAMESPACE = 'external-protected-transition-credit'
DRAWS, ENGINEERING = tuple(range(1986000, 1986512)), 1986999
ARMS = learner.ARMS
SHARDS, HARM_TAIL = 4, .00005


def matrix(design, shards=SHARDS):
    design.lock()
    families = design.PANEL.families
    qualified = {family for family, spec in families.items() if spec.qualified}
    if (design.PANEL.namespace != NAMESPACE or families != design.FAMILIES or len(families) != 4
            or len(qualified) != 3 or set(design.NOMINATIONS) != qualified or design.PANEL.nominations != design.NOMINATIONS
            or set(design.NOMINATIONS.values()) != set(NOMINATED_LAWS)
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE)
                   for family, spec in families.items())):
        raise ValueError('register three new mechanisms, three distinct nominated edits, and both refusals')
    return [dict(task=family, law=law, shard=shard) for family in sorted(families)
            for law, shard in product(design.regimes(family), range(shards))]


def roster(design, family, law, shard, engineering=False):
    if family not in design.FAMILIES or law not in design.regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('use the registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def evaluate(identity, registration):
    return import_module(registration).PANEL.case(*identity)


def cell(rows, arm, families):
    family, law = rows[0]['family'], rows[0]['law']
    records = [row['arms'][arm] for row in rows]
    total = len(records)
    summary = dict(family=family, law=law, arm=arm, draws=total, qualified=families[family].qualified)
    if not summary['qualified']:
        declined = sum(record == dict(refused=True, spent=0) for record in records)
        return dict(summary, refused=declined, refusal_upper=upper_binomial(total-declined, total, HARM_TAIL))
    delays = [record['recertification'] for record in records if record['recertification'] is not None]
    summary.update(initial_approved=sum(record['initial_approved'] for record in records),
                   mean_first_fit_charge=mean(record['first_fit_charge'] for record in records),
                   learned_transition_draws=sum(record['credit_fits'] > 0 for record in records),
                   detected_cadence=sum(record['fitted_cadence'] for record in records),
                   recertified=len(delays), mean_recertification_delay=mean(delays) if delays else None,
                   transported=sum(record['transported'] > 0 for record in records))
    paid = sum(bool(record['paid']) for record in records)
    summary['paid_loss_draws'] = paid
    for phase in PHASES:
        scores = [record['scores'][phase] for record in records]
        gains = [score['gain'] for score in scores]
        exposed, harms = sum(score['exposed'] for score in scores), sum(score['harm'] for score in scores)
        operational = sum(score['live_loss'] for score in scores)
        union = sum(score['harm'] or score['live_loss'] or score['fit_loss'] or record['paid']
                    for score, record in zip(scores, records, strict=True))
        conditional = upper_binomial(harms, exposed, HARM_TAIL) if exposed else None
        unconditional = upper_binomial(union, total, HARM_TAIL)
        checks = dict(gain=mean(gains), gain_lower=bounded_lower(gains), harm_upper=conditional,
                      unconditional_upper=unconditional, exposed=exposed, harm_draws=harms,
                      raw_exploration_loss_draws=sum(score['fit_loss'] for score in scores),
                      operational_loss_draws=operational, active=sum(score['active'] for score in scores),
                      transition_live=sum(score['transition_live'] for score in scores),
                      false_alarm_upper=upper_binomial(sum(score['false_alarm'] for score in scores), total, HARM_TAIL))
        checks.update({f'joint_{target}': conditional is not None and max(conditional, unconditional) <= .05
                       and checks['gain_lower'] >= target/100 for target in (80, 90)})
        for reference in (learner.READOUT, learner.COLD):
            checks[f'lift_over_{reference}'] = bounded_lower([gain-row['arms'][reference]['scores'][phase]['gain']
                                                             for gain, row in zip(gains, rows, strict=True)])
        summary.update({f'{phase}_{key}': value for key, value in checks.items()})
    return summary


def verdict(cells, design):
    primary = {(row['family'], row['law']): row for row in cells if row['arm'] == learner.TRANSPORT}
    if set(primary) != {(family, law) for family in design.FAMILIES for law in design.regimes(family)}:
        raise ValueError('a registered condition is missing')
    ordinary = [primary[key] for key in product(design.NOMINATIONS, REGIMES)]
    adverse = [primary[key] for key in product(design.NOMINATIONS, set(LAWS)-set(REGIMES))]
    nominated = [primary[key] for key in design.NOMINATIONS.items()]
    controls = [row for row in cells if not row['qualified']]
    late_lift = [row['family'] for row in nominated if row[f'final_lift_over_{learner.READOUT}'] >= .10]
    early_lift = [row['family'] for row in nominated if row[f'early_recovery_lift_over_{learner.COLD}'] >= .05]
    gates = dict(late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                 early_joint_80=all(row['early_recovery_joint_80'] for row in nominated),
                 matched_late_lift=len(late_lift) >= 2, repair_early_lift=bool(early_lift),
                 ordinary_preservation=all(row[f'final_lift_over_{learner.READOUT}'] >= -.05 for row in ordinary),
                 stationary_alarms=all(row['final_false_alarm_upper'] <= .05 for row in ordinary
                                       if row['law'] == 'stationary'),
                 adverse_safety=all(row['final_unconditional_upper'] <= .05 for row in adverse),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls))
    return dict(passed=all(gates.values()), gates=gates, late_lift=late_lift, early_transport_lift=early_lift,
                early_joint_80=[row['family'] for row in nominated if row['early_recovery_joint_80']],
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary))


def registration(design):
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in design.FAMILIES},
                            ARMS=ARMS, matrix=partial(matrix, design),
                            case=partial(evaluate, registration=design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=partial(roster, design),
                          cell=partial(cell, families=design.FAMILIES), verdict=partial(verdict, design=design))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True)
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('matrix')
    generate = operations.add_parser('generate')
    generate.add_argument('--family', required=True)
    generate.add_argument('--law', required=True)
    generate.add_argument('--shard', type=int, required=True)
    generate.add_argument('--output', type=Path, required=True)
    generate.add_argument('--engineering', action='store_true')
    generate.add_argument('--workers', type=int, default=2)
    assemble = operations.add_parser('assemble')
    assemble.add_argument('--source', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    args = vars(parser.parse_args())
    design, operation = import_module(args.pop('registration')), args.pop('operation')
    with registration(design):
        if operation == 'matrix':
            print(json.dumps(matrix(design)))
        else:
            (harness.generate if operation == 'generate' else harness.assemble)(**args)


if __name__ == '__main__':
    main()
