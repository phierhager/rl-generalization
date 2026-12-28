"""Register a same-evidence test of pooled and contextual policy screening."""

from hashlib import sha256
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import coherent_context_screen as screen
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.sequential_readout_entry import TOTAL, schedule
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


ARMS = screen.ARMS
FAMILIES = scope.panel.FAMILIES
SHARDS, TAIL = 4, .00005
DRAWS, ENGINEERING = tuple(range(1991400, 1991912)), 1991999
LOCK = ROOT/'wide_transfer/coherent-context-screen-lock.json'
SOURCES = ('WIDE_TRANSFER_COHERENT_CONTEXT_SCREEN.md', '.github/workflows/wide-transfer-coherent-context-screen.yml',
           'wide_transfer/coherent_context_screen.py', 'wide_transfer/coherent_context_screen_study.py',
           'wide_transfer/coherent_discovery_development.py', 'wide_transfer/coherent_archive_development.py',
           'wide_transfer/discovery-reset-scope-lock.json', 'wide_transfer/discovery_reset_scope_study.py',
           'wide_transfer/discovery-reset-scope-verdict.json', 'wide_transfer/ranking_feature_selection_study.py',
           'wide_transfer/readout_decision_selection.py', 'wide_transfer/recurrent_interface_invariance.py',
           'wide_transfer/sequential_readout_entry.py',
           'wide_transfer/local_effect_composition_study.py')


def laws(family):
    return scope.laws(family)


def ordinary_reference(world):
    def public(observation):
        return observation[0] if isinstance(observation, tuple) else observation

    return Reference(scope.panel.reference(world), public)


SERVICE = SimpleNamespace(Episodes=scope.panel.Episodes, reference=ordinary_reference, ceiling=scope.panel.ceiling)


def matrix(shards):
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('each shard needs one registered family and law')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-coherent-context-screen:{family}:{draw}'
    world = scope.Episodes(family, law, 0, f'{seed}:fit')
    row = dict(task=family, family=family, law=law, draw=draw)
    try:
        capability = world.pressure_capability()
        if capability is None or not world.interface.can_preserve_retreat:
            return dict(row, arms={arm:dict(refused=True, charged=world.spent) for arm in ARMS})
        deadline = TOTAL-(world.interface.horizon+1)*len(schedule(capability, seed))
        rules, evidence = screen.fit(world, scope.panel.reference(world), capability, world.baseline,
                                     lambda _:world.raw, seed, deadline)
    finally:
        world.close()
    arms = {}
    with patch.object(entry, 'restore', screen.restore):
        for arm in ARMS:
            result = entry.admit_and_assess(SERVICE, family, law, seed, rules[arm], evidence['charge'])
            audit = result.pop('audit')
            arms[arm] = dict(result, status=audit['status'], entry_trials=len(audit.get('entry_evidence', ())),
                             clearance=audit.get('certified_gain'),
                             audit_sha256=sha256(repr(audit).encode()).hexdigest(),
                             routed=evidence.get('route_counts', {}).get(arm, 0),
                             screened_context_resets=evidence.get('tested_context_mass', {}).get(arm, 0))
    return dict(row, evidence=evidence, arms=arms)


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    records = [row['arms'][arm] for row in rows]
    n = len(records)
    summary = dict(family=family, law=law, arm=arm, draws=n)
    if family == scope.panel.REFUSAL:
        refused = sum(record == dict(refused=True, charged=0) for record in records)
        return dict(summary, refused=refused, refusal_upper=upper_binomial(n-refused, n, TAIL))

    risky = [result['losses'] > 0 or result['status'] in ('ordinary_loss', 'mode_mismatch')
             or not row['evidence']['valid'] for result, row in zip(records, rows, strict=True)]
    active = sum(result['approved'] for result in records)
    harms = sum(result['losses'] > 0 for result in records if result['approved'])
    conditional = upper_binomial(harms, active, TAIL) if active else None
    unconditional = upper_binomial(sum(risky), n, TAIL)
    gains = [record['offered'] for record in records]
    base = [row['arms'][screen.POOLED]['offered'] for row in rows]
    lower = bounded_lower(gains)
    safe = conditional is not None and max(conditional, unconditional) <= .05
    return dict(summary, approved=active, proposed=sum(record['mode'] is not None for record in records),
                mean_offered_gain=mean(gains), gain_lower=lower,
                paired_lift_lower=bounded_lower([a-b for a,b in zip(gains, base, strict=True)]),
                raw_fitting_loss_draws=sum(not row['evidence']['valid'] for row in rows),
                ordinary_entry_loss_draws=sum(record['status']=='ordinary_loss' for record in records),
                stress_rejections=sum(record['status']=='probe_loss' for record in records),
                fresh_harm_draws=harms, any_harm_draws=sum(risky), conditional_upper=conditional,
                unconditional_upper=unconditional, joint_80=safe and lower >= .80, joint_90=safe and lower >= .90,
                mean_charge=mean(record['charged'] for record in records), mean_routed=mean(record['routed'] for record in records),
                mean_screened_context_resets=mean(record['screened_context_resets'] for record in records),
                mean_seen_contexts=mean(row['evidence']['contexts'] for row in rows),
                mean_bank_size=mean(row['evidence']['bank'] for row in rows),
                mean_positive_fit=mean(row['evidence']['positive'] for row in rows))


def verdict(cells):
    primary = {(row['family'], row['law']):row for row in cells if row['arm'] == screen.CONTEXT}
    if set(primary) != {(family,law) for family in FAMILIES for law in laws(family)}:
        raise ValueError('every qualified and refusal condition must be scored')
    relay = [primary[scope.panel.RELAY,law] for law in ('stationary', scope.panel.NOMINATIONS[scope.panel.RELAY])]
    ordinary = [primary[family,law] for family, nomination in scope.panel.NOMINATIONS.items()
                for law in ('stationary', nomination)]
    adverse = [primary[key] for key in product(scope.panel.NOMINATIONS, scope.ADVERSE)]
    controls = [row for row in cells if row['family'] == scope.panel.REFUSAL]
    gates = dict(relay_lift=all(row['paired_lift_lower'] >= .10 for row in relay),
                 relay_joint_80=all(row['joint_80'] for row in relay),
                 ordinary_preservation=all(row['paired_lift_lower'] >= -.05 for row in ordinary
                                           if row['family'] != scope.panel.RELAY),
                 ordinary_safety=all(row['conditional_upper'] is not None
                                     and max(row['conditional_upper'],row['unconditional_upper']) <= .05 for row in ordinary),
                 adverse_safety=all(row['unconditional_upper'] <= .05 for row in adverse),
                 scope=all(row['raw_fitting_loss_draws'] == 0 for row in (*ordinary, *adverse)),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls))
    return dict(gates=gates, passed=all(gates.values()),
                ordinary_joint_80=[(row['family'],row['law']) for row in ordinary if row['joint_80']],
                ordinary_joint_90=[(row['family'],row['law']) for row in ordinary if row['joint_90']])


def check_assignments():
    rewards = {(5,0):[1.,1.], (5,1):[.2,.2], (6,0):[.2,.2], (6,1):[1.,1.], (7,0):[.2,.2]}
    routes = screen.route_tables(rewards, {5:4,6:4,7:2}, 2, .2)
    if routes != {screen.POOLED:{5:0,6:0,7:0}, screen.CONTEXT:{5:0,6:1}}:
        raise ValueError('a context-checked proposal must use positive local evidence without pooling a conflicting start')
    scope.check_reset_receipt()


def registration():
    with scope.registration():
        scope.harness.seal()
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL,
                          cell=cell, verdict=verdict, roster=roster)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
