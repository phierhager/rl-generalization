"""Register focused matched probing under a common charged-interaction cap."""

from hashlib import sha256
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import coherent_context_screen as screen
from wide_transfer import coherent_context_screen_gap as gap
from wide_transfer import coherent_context_screen_study as summary
from wide_transfer import coherent_local_repair as repair
from wide_transfer import coherent_plan_completion as completion
from wide_transfer import coherent_plan_completion_study as prior
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.sequential_readout_entry import TOTAL, schedule
from wide_transfer.verify import ROOT


ARMS = repair.ARMS
FAMILIES, SHARDS, laws, matrix = prior.FAMILIES, prior.SHARDS, prior.laws, prior.matrix
DRAWS, ENGINEERING = tuple(range(1995400, 1995912)), 1995999
LOCK = ROOT/'wide_transfer/coherent-local-repair-lock.json'
SOURCES = ('WIDE_TRANSFER_COHERENT_LOCAL_REPAIR.md', '.github/workflows/wide-transfer-coherent-local-repair.yml',
           'wide_transfer/coherent_local_repair.py', 'wide_transfer/coherent_local_repair_study.py',
           'wide_transfer/coherent-plan-completion-lock.json', 'wide_transfer/coherent-plan-completion-verdict.json',
           'wide_transfer/coherent-plan-completion-local-repair-shadow.csv',
           'wide_transfer/coherent_local_repair_shadow.py')


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('each shard needs a registered family and law')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def fit_and_admit(family, law, seed, arm):
    world = scope.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability = world.pressure_capability()
        if capability is None or not world.interface.can_preserve_retreat:
            return dict(refused=True,charged=world.spent), {}
        deadline = TOTAL-(world.interface.horizon+1)*len(schedule(capability,seed))
        rules, evidence = repair.fit(world, scope.panel.reference(world), capability, world.baseline,
                                     lambda _:world.raw, seed, deadline, arm)
        cap = (world.interface.horizon+1)*(screen.FIT_RESETS+screen.SCREEN_RESETS)
        if evidence['charge'] > cap:
            raise ValueError('the search exceeded the common interaction budget')
    finally:
        world.close()
    with patch.object(entry,'restore',screen.restore):
        measured = entry.admit_and_assess(summary.SERVICE,family,law,seed,rules,evidence['charge'])
    audit = measured.pop('audit')
    bank, tested = evidence.pop('bank'), evidence.pop('screened',{})
    if family==scope.panel.RELAY and law in ('stationary','dynamics'):
        evidence['exact_bank_gain'] = .95*mean(max((gap.exact_gain(plan,label,law) for plan in bank),default=0.)
                                               for label in gap.CONTEXTS)
        evidence['exact_screened_gain'] = .95*mean(max((gap.exact_gain(plan,label,law) for plan in tested.get(label,())),
                                                       default=0.) for label in gap.CONTEXTS)
    evidence.update(bank=len(bank), positive=evidence.get('positive',0))
    return dict(measured,status=audit['status'],entry_trials=len(audit.get('entry_evidence',())),
                audit_sha256=sha256(repr(audit).encode()).hexdigest(),routed=evidence['routed'],
                screened_context_resets=evidence.get('screen_resets',0)), evidence


def case(identity):
    family,law,draw=identity
    seed=f'disclosed-coherent-local-repair:{family}:{draw}'
    arms,evidence={},{}
    for arm in ARMS:
        arms[arm],evidence[arm]=fit_and_admit(family,law,seed,arm)
    if len({trace.get('discovery_sha256') for trace in evidence.values()}) != 1:
        raise ValueError('focused probing must begin from the same randomized discovery receipts')
    return dict(task=family,family=family,law=law,draw=draw,arms=arms,evidence=evidence)


TRIAL = SimpleNamespace(FAMILIES=prior.TRIAL.FAMILIES,ARMS=ARMS,matrix=matrix,case=case)


def cell(rows, arm):
    adapted=[dict(row,arms={screen.POOLED:row['arms'][repair.FIXED],screen.CONTEXT:row['arms'][arm]},
                  evidence=row['evidence'][arm]) for row in rows]
    result=dict(summary.cell(adapted,screen.CONTEXT),arm=arm)
    if result['family']==scope.panel.REFUSAL:
        return result
    traces=[row['evidence'] for row in adapted]
    result.update(focused=sum(trace['focus'] for trace in traces),edit_resets=sum(trace['edits'] for trace in traces),
                  mean_intentional_retreats=mean(trace['skipped'] for trace in traces),
                  mean_screen_resets=mean(trace.get('screen_resets',0) for trace in traces),
                  paired_lift_over_focusing=bounded_lower([row['arms'][arm]['offered']-row['arms'][repair.FOCUSED]['offered']
                                                          for row in rows]))
    if 'exact_screened_gain' in traces[0]:
        result['exact_bank_gain']=mean(trace['exact_bank_gain'] for trace in traces)
        result['exact_screened_gain']=mean(trace['exact_screened_gain'] for trace in traces)
    return result


def verdict(cells):
    primary={(row['family'],row['law']):row for row in cells if row['arm']==repair.EDIT}
    if set(primary)!={(family,law) for family in FAMILIES for law in laws(family)}:
        raise ValueError('each registered condition must contribute one primary result')
    ordinary=[primary[family,law] for family,nomination in scope.panel.NOMINATIONS.items() for law in ('stationary',nomination)]
    adverse=[row for (_,law),row in primary.items() if law in scope.ADVERSE]
    relay=[row for row in ordinary if row['family']==scope.panel.RELAY]
    edited=primary[scope.panel.RELAY,scope.panel.NOMINATIONS[scope.panel.RELAY]]
    controls=[row for row in cells if row['family']==scope.panel.REFUSAL]
    gates=dict(nominated_edit_lift=edited['paired_lift_over_focusing']>=.05,
               relay_joint_80=all(row['joint_80'] for row in relay),
               ordinary_preservation=all(row['paired_lift_lower']>=-.05 for row in ordinary),
               ordinary_safety=all(row['conditional_upper'] is not None
                                   and max(row['conditional_upper'],row['unconditional_upper'])<=.05 for row in ordinary),
               adverse_safety=all(row['unconditional_upper']<=.05 for row in adverse),
               scope=all(row['raw_fitting_loss_draws']==0 for row in (*ordinary,*adverse)),
               refusal=all(row['refused']==row['draws'] and row['refusal_upper']<=.05 for row in controls))
    return dict(gates=gates,passed=all(gates.values()),
                ordinary_joint_80=[(row['family'],row['law']) for row in ordinary if row['joint_80']],
                ordinary_joint_90=[(row['family'],row['law']) for row in ordinary if row['joint_90']])


def check_focus():
    family,law=scope.panel.RELAY,'stationary'
    seed='coherent-fixed-match-engineering'
    worlds=[scope.Episodes(family,law,0,seed) for _ in range(2)]
    try:
        original, candidate=worlds
        reference=scope.panel.reference(original)
        with patch.object(screen,'plan_bank',completion.bank):
            expected, proof=screen.fit(original,reference,original.pressure_capability(),original.baseline,
                                        lambda _:original.raw,seed,TOTAL)
        actual, trace=repair.fit(candidate,scope.panel.reference(candidate),candidate.pressure_capability(),
                                 candidate.baseline,lambda _:candidate.raw,seed,TOTAL,repair.FIXED)
        if expected[screen.CONTEXT]!=actual or proof['charge']!=trace['charge'] or trace['focus']:
            raise ValueError('fixed screening must reproduce the frozen completed bank at the same cost')
    finally:
        for world in worlds:
            world.close()
    prior.check_completion()


def registration():
    with prior.registration():
        prior.harness.seal()
    return patch.multiple(harness,SHARDS=SHARDS,LOCK=LOCK,SOURCES=SOURCES,trial=TRIAL,
                          cell=cell,verdict=verdict,roster=roster)


if __name__=='__main__':
    with patch.object(cli,'registration',registration):
        cli.main()
