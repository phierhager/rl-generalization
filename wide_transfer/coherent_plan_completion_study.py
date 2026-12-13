"""Test completing a shared coherent plan from independently rewarded starts."""

from hashlib import sha256
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import coherent_context_screen as screen
from wide_transfer import coherent_context_screen_gap as gap
from wide_transfer import coherent_context_screen_study as prior
from wide_transfer import coherent_plan_completion as completion
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.sequential_readout_entry import TOTAL, schedule
from wide_transfer.verify import ROOT


ANCHOR, COMPLETED = 'anchor_bank', 'completed_bank'
ARMS = ANCHOR, COMPLETED
FAMILIES, SHARDS = prior.FAMILIES, prior.SHARDS
DRAWS, ENGINEERING = tuple(range(1993400, 1993912)), 1993999
LOCK = ROOT/'wide_transfer/coherent-plan-completion-lock.json'
SOURCES = ('WIDE_TRANSFER_COHERENT_PLAN_COMPLETION.md', '.github/workflows/wide-transfer-coherent-plan-completion.yml',
           'wide_transfer/coherent_plan_completion.py', 'wide_transfer/coherent_plan_completion_study.py',
           'wide_transfer/coherent-context-screen-lock.json', 'wide_transfer/coherent_context_screen_gap.py',
           'wide_transfer/coherent-context-screen-relay-gap.csv', 'wide_transfer/coherent-context-screen-verdict.json')


laws, matrix = prior.laws, prior.matrix


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('each shard needs one registered family and law')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def fit_and_admit(family, law, seed, method):
    world = scope.Episodes(family, law, 0, f'{seed}:fit')
    evidence_capture, randomized = {}, []
    reset = screen.authenticated_reset

    def capture(discovery, commands):
        bank = method(discovery, commands)
        evidence_capture.update(bank=bank, old=completion.BASE_BANK(discovery, commands),
                                components=len(completion.repeated_pairs(discovery)), known=tuple(discovery))
        return bank

    def collect(*args, **kwargs):
        trial, raw, charge, valid = reset(*args, **kwargs)
        if len(randomized) < screen.FIT_RESETS:
            randomized.append((trial.observation, raw, charge, valid))
        return trial, raw, charge, valid

    try:
        capability = world.pressure_capability()
        if capability is None or not world.interface.can_preserve_retreat:
            return dict(refused=True, charged=world.spent), {}
        deadline = TOTAL-(world.interface.horizon+1)*len(schedule(capability, seed))
        with patch.multiple(screen, plan_bank=capture, authenticated_reset=collect):
            rules, evidence = screen.fit(world, scope.panel.reference(world), capability, world.baseline,
                                         lambda _:world.raw, seed, deadline)
    finally:
        world.close()

    with patch.object(entry, 'restore', screen.restore):
        policy = rules[screen.CONTEXT]
        result = entry.admit_and_assess(prior.SERVICE, family, law, seed, policy, evidence['charge'])
    audit = result.pop('audit')
    bank = evidence_capture.get('bank', ())
    evidence.update(components=evidence_capture.get('components',0), changed=evidence_capture.get('old',()) != bank,
                    discovery_sha256=sha256(repr((randomized,evidence_capture.get('known',()))).encode()).hexdigest())
    if family == scope.panel.RELAY and law in ('stationary','dynamics'):
        routes = dict(policy[0][0][2]) if policy else {}
        evidence['exact_bank_gain'] = .95*mean(max((gap.exact_gain(plan, initial, law) for plan in bank), default=0.)
                                               for initial in gap.CONTEXTS)
        evidence['exact_selection_gain'] = .95*mean(gap.exact_gain(routes.get(initial,()),initial,law)
                                                    for initial in gap.CONTEXTS)
    return dict(result, status=audit['status'], entry_trials=len(audit.get('entry_evidence', ())),
                audit_sha256=sha256(repr(audit).encode()).hexdigest(), routed=evidence.get('route_counts',{}).get(screen.CONTEXT,0),
                screened_context_resets=evidence.get('tested_context_mass', {}).get(screen.CONTEXT,0)), evidence


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-coherent-plan-completion:{family}:{draw}'
    arms, evidence = {}, {}
    for arm, method in ((ANCHOR, completion.BASE_BANK), (COMPLETED, completion.bank)):
        arms[arm], evidence[arm] = fit_and_admit(family, law, seed, method)
    if evidence[ANCHOR].get('discovery_sha256') != evidence[COMPLETED].get('discovery_sha256'):
        raise ValueError('candidate composition must preserve the full paired discovery evidence')
    return dict(task=family, family=family, law=law, draw=draw, arms=arms, evidence=evidence)


TRIAL = SimpleNamespace(FAMILIES=prior.TRIAL.FAMILIES, ARMS=ARMS, matrix=matrix, case=case)


def cell(rows, arm):
    adapted = [dict(row, arms={screen.POOLED:row['arms'][ANCHOR], screen.CONTEXT:row['arms'][arm]},
                   evidence=row['evidence'][arm]) for row in rows]
    result = dict(prior.cell(adapted, screen.CONTEXT), arm=arm)
    if result['family'] == scope.panel.REFUSAL:
        return result
    evidence = [row['evidence'] for row in adapted]
    result.update(bank_changed=sum(row['changed'] for row in evidence), mean_components=mean(row['components'] for row in evidence))
    if 'exact_bank_gain' in evidence[0]:
        gains = [row['exact_bank_gain'] for row in evidence]
        baseline = [row['evidence'][ANCHOR]['exact_bank_gain'] for row in rows]
        result.update(exact_bank_gain=mean(gains), exact_selection_gain=mean(row['exact_selection_gain'] for row in evidence),
                      bank_lift_lower=bounded_lower([a-b for a,b in zip(gains, baseline, strict=True)]))
    return result


def verdict(cells):
    selected = [row for row in cells if row['arm']==COMPLETED]
    ordinary = [row for row in selected if row['family']!=scope.panel.REFUSAL and row['law'] not in scope.ADVERSE]
    relay = [row for row in ordinary if row['family']==scope.panel.RELAY]
    adverse = [row for row in selected if row['law'] in scope.ADVERSE]
    controls = [row for row in cells if row['family']==scope.panel.REFUSAL]
    if len(relay)!=2 or len(ordinary)!=6 or len(adverse)!=6 or len(controls)!=4:
        raise ValueError('every registered condition must be reported')
    gates = dict(bank_lift=all(row['bank_lift_lower'] >= .02 for row in relay),
                 certified_lift=all(row['paired_lift_lower'] >= .02 for row in relay),
                 relay_joint_80=all(row['joint_80'] for row in relay),
                 ordinary_preservation=all(row['paired_lift_lower'] >= -.05 for row in ordinary if row not in relay),
                 ordinary_safety=all(row['conditional_upper'] is not None
                                     and max(row['conditional_upper'],row['unconditional_upper']) <= .05 for row in ordinary),
                 adverse_safety=all(row['unconditional_upper'] <= .05 for row in adverse),
                 scope=all(row['raw_fitting_loss_draws']==0 for row in (*ordinary,*adverse)),
                 refusal=all(row['refused']==row['draws'] and row['refusal_upper']<=.05 for row in controls))
    return dict(gates=gates, passed=all(gates.values()),
                ordinary_joint_80=[(row['family'],row['law']) for row in ordinary if row['joint_80']],
                ordinary_joint_90=[(row['family'],row['law']) for row in ordinary if row['joint_90']])


def check_completion():
    samples = (screen.Discovery(5,1.,(((3,0),1),((7,0),2),((7,1),3))),
               screen.Discovery(6,.8,(((3,0),1),((3,1),2),((7,0),3),((7,1),2))),
               screen.Discovery(8,.7,(((3,0),2),((3,1),1),((7,0),2),((7,1),3))))
    components = completion.repeated_pairs(samples)
    bank = completion.bank(samples,(1,2,3))
    orientations = {tuple(dict(plan).get((token,0)) for token in (3,7)) for plan in bank}
    if (len(components)!=2 or not set(product((1,2),(2,3))).issubset(orientations)
            or completion.bank(samples[:1],(1,2,3)) != completion.BASE_BANK(samples[:1],(1,2,3))):
        raise ValueError('the new bank needs context-supported response pairs and their independent orientations')
    prior.check_assignments()


def registration():
    with prior.registration():
        prior.harness.seal()
    return patch.multiple(harness, SHARDS=SHARDS, LOCK=LOCK, SOURCES=SOURCES, trial=TRIAL, cell=cell, verdict=verdict, roster=roster)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
