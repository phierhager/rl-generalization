"""Resolve which fault strata can harm the exact guarded repair that was approved."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from math import prod
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import guarded_policy
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.repair_validation_study import normalized
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer import scope_monitor_panel as panel
from wide_transfer.scope_monitor_study import matrix
from wide_transfer.scope_monitor_transfer import ARMS, GUARD
from wide_transfer.transport_learner import CheckedTrials


RESETS = 64
STRATA = tuple(product((False, True), repeat=2))
LAWS = ('dynamics', ALIAS, MISDIRECTED)


def registered_repairs(source, design, arms):
    seal = design.lock()
    jobs = matrix(design)['include']
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in jobs}
    files = sorted(source.rglob('*.jsonl.gz'))
    if len(files) != len(expected) or {path.name for path in files} != expected:
        raise ValueError('fault diagnostics need the full registered shard roster')
    counts = defaultdict(Counter)
    seen = set()
    for path in files:
        _, rows = verified_shard(path, seal)
        for row in rows:
            family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
            if law not in LAWS:
                continue
            identity = family, law, draw
            if identity in seen or draw not in design.DRAWS:
                raise ValueError('a diagnostic outcome was repeated or outside the registration')
            seen.add(identity)
            for arm in arms:
                record = row['arms'][arm]
                repair = record['repair']
                if not (repair and repair['approved'] and row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][-1]):
                    continue
                plan, scope = live_at(record['timeline'], repair['finish'])
                lease = normalized(plan), tuple((time, action, tuple(cues)) for time, action, cues in scope)
                counts[family, law, arm][lease] += 1
    roster = set(product((f for f, spec in design.FAMILIES.items() if spec.qualified), LAWS, design.DRAWS))
    if seen != roster:
        raise ValueError('the qualification has an incomplete set of fault comparisons')
    return counts


def measured_strata(family, lease, design=panel, guard=GUARD):
    task = design.MECHANISMS[family]
    measured = []
    for stratum in STRATA:
        harmed = withdrawals = 0
        for index in range(RESETS):
            world = design.Episodes(family, 'dynamics', 0, f'scope-fault-diagnostic:{family}:{index}')
            world.forced = stratum
            try:
                reference = DeadlineController(design.reference(world))
                candidate = guarded_policy(reference, lease, task.horizon, guard)
                guarded = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
                trial = episode(guarded, task.horizon + 1, candidate)
                if world.blocked or not world.baseline <= trial.returned <= task.ceiling + 1e-12:
                    raise ValueError('forced-stratum replay violated the protection contract')
                harmed += world.raw < world.baseline
                withdrawals += candidate.base.withdrawal(trial) is not None
            finally:
                world.close()
        measured.append((harmed / RESETS, withdrawals / RESETS))
    return measured


def mixture(rates):
    return [prod(rate if active else 1. - rate for rate, active in zip(rates, stratum, strict=True)) for stratum in STRATA]


def summarize(source, output, design=panel, arms=ARMS, guard=GUARD):
    counts = registered_repairs(source, design, arms)
    by_policy = {}
    rows = []
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        task = design.MECHANISMS[family]
        for law, arm in product(LAWS, arms):
            leases = counts[family, law, arm]
            for lease in leases:
                key = family, lease
                if key not in by_policy:
                    by_policy[key] = measured_strata(family, lease, design, guard)
            approved = sum(leases.values())
            risks, exits = [], []
            for index in range(len(STRATA)):
                strata = [(count, *by_policy[family, lease][index]) for lease, count in leases.items()]
                risks.append(sum(count * risk for count, risk, _ in strata) / approved if approved else None)
                exits.append(sum(count * withdrawal for count, _, withdrawal in strata) / approved if approved else None)

            def mixture_risk(rates):
                return sum(risk * weight for risk, weight in zip(risks, mixture(rates), strict=True)) if approved else None

            rows.append(dict(family=family, regime=law, arm=arm, approved=approved, distinct_leases=len(leases),
                             repair_fault_only=risks[1], control_fault_only=risks[2], both_faults=risks[3], neither=risks[0],
                             repair_fault_only_withdrawal=exits[1], control_fault_only_withdrawal=exits[2],
                             ordinary_episode_risk=mixture_risk(task.ordinary), aligned_episode_risk=mixture_risk(task.aligned),
                             misdirected_episode_risk=mixture_risk((task.aligned[0], task.ordinary[1]))))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)
