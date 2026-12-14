"""Compare cold discovery, role reuse and decision-binding reuse through hidden edits."""

from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import conditional_report_repair as repair
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import live_terminal_repair_study as live
from wide_transfer import terminal_structure_external_panel as diagnosis
from wide_transfer import timed_readout_external_panel as inspection
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.verify import ROOT


DIAGNOSIS, INSPECTION, REFUSAL = diagnosis.tasks.DIAGNOSIS, inspection.MEMORY_FAMILY, diagnosis.REFUSAL
FAMILIES = {DIAGNOSIS: diagnosis, INSPECTION: inspection, REFUSAL: diagnosis}
ARMS = repair.COLD, repair.REFIT, repair.REBIND
NOMINATIONS = {DIAGNOSIS: 'dynamics', INSPECTION: 'objective'}
FIT_CHARGE, SHARDS = 22528, 4
DRAWS, ENGINEERING = tuple(range(2043000, 2043512)), 2042999
LOCK = ROOT/'wide_transfer/conditional-report-repair-lock.json'
SOURCES = (
    'WIDE_TRANSFER_CONDITIONAL_REPORT_REPAIR.md', '.github/workflows/wide-transfer-conditional-report-repair.yml',
    'wide_transfer/conditional_report_repair.py', 'wide_transfer/conditional_report_repair_study.py',
    'wide_transfer/adaptive_readout_producer.py', 'wide_transfer/acquired_readout_roles.py',
    'wide_transfer/live_terminal_repair_study.py', 'wide_transfer/recurrent_failure_budget_development.py',
    'wide_transfer/sequential_readout_entry.py', 'wide_transfer/terminal-structure-external-panel-verdict.json',
    'wide_transfer/terminal-structure-qualification-lock.json', 'wide_transfer/timed-readout-external-panel-lock.json',
)
service, admission, harness, cli = live.service, live.admission, live.harness, live.cli


def laws(family):
    return FAMILIES[family].regimes(family)


def reference(world):
    return Reference(FAMILIES[world.family].reference(world), lambda obs: obs[0] if isinstance(obs, tuple) else obs)


def collect(family, law, change, seed, arm):
    world = FAMILIES[family].Episodes(family, law, change, seed)
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not scope.available_scope(cap.catalogue):
            return dict(refused=True, spent=world.spent)
        agent, baseline, floor = repair.Repair(arm), reference(world), world.baseline
        span = world.interface.horizon+1

        def certify(native, checked, baseline, capability, proposal, retreat, score, attempt_seed, *, reset):
            ticket, audit = admission.short_admission(native, checked, baseline, capability, proposal, retreat,
                                                       score, attempt_seed, reset=reset)
            admission.verify_admission(audit, capability, retreat, span, attempt_seed)
            if ticket is not None:
                agent.admitted(proposal, audit, capability.catalogue.ordinary, retreat)
            return ticket, audit

        with (live.fault_clock(world), patch.multiple(service, short_admission=certify, FIT_CHARGE=FIT_CHARGE),
              patch.multiple(admission.admission, RESET_REPEATS=live.STRESS, control=repair.producer.control)):
            history = service.run(world, baseline, seed, floor, lambda _: world.raw, arm, build=agent.fit,
                                  entry_reset=live.authenticated_reset, limits=live.RETAINED_LEASE_RISKS, after_loss=False)
        for attempt in history['attempts']:
            fit = attempt['fitted']
            returns = (*fit['checks'], *fit['searches'], *fit['source'])
            if (sum(row[2] for row in returns) != fit['fit_charge'] or fit['start'] != attempt['start']
                    or any(not 1 <= row[2] <= span for row in returns)):
                raise ValueError('report acquisition must preserve the authenticated interaction charge')
            if fit['reused'] and (fit['revalidation'] != 'retained' or not attempt['rules']
                                  or fit['retained_ratio'] < repair.RETAINED_GAIN):
                raise ValueError('reused bindings require stable source roles and a fresh payoff check')
            if attempt['approved'] and attempt['finish'] != attempt['audit']['finish']:
                raise ValueError('service cannot start before a completed audit')
        if getattr(world, 'discovery_scope', False) or any(getattr(world, 'discovery_strata', ())):
            raise ValueError('neutral scope must end before admission or service')
        return history
    finally:
        world.close()


def score(family, law, seed, rules):
    if not rules:
        return dict(gain=0., raw_loss=False, valid=True)
    design = FAMILIES[family]
    world = design.Episodes(family, law, 0, f'{seed}:assess')
    try:
        cap, floor = world.pressure_capability(), world.baseline
        actor = repair.producer.control(reference(world), world.interface.horizon, rules, evidence=True)
        reader = live.CheckedTrials(live.EvidenceEpisodes(world, world.read_before_action))
        tests = [live.authenticated_reset(world, reader, actor, cap.catalogue.ordinary, floor, lambda _: world.raw)
                 for _ in range(live.ASSESSMENTS)]
        returns = [value for _, value, _, _ in tests]
        return dict(gain=(mean(returns)-floor)/(design.ceiling(family, law)-floor),
                    raw_loss=min(returns) < floor, valid=all(valid for _, _, _, valid in tests))
    finally:
        world.close()


def summarize(family, law, seed, history, change, clocks):
    with patch.object(live, 'score', score):
        outcome = live.summarize(family, law, seed, history, change, clocks)
    if history['refused']:
        return outcome
    for trial, attempt in zip(outcome['trials'], history['attempts'], strict=True):
        fit = attempt['fitted']
        trial.update(bank=fit['bank'], retained_ratio=fit.get('retained_ratio'), source=fit['source'],
                     cold_evidence=fit.get('cold_evidence'), audit_charge=attempt['finish']-attempt['audit']['start'],
                     rule_tag=attempt['rules'][0][0][0] if attempt['rules'] else None)
    return outcome


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-checked-report-repair:{family}:{draw}'
    rng = Random(f'{seed}:clocks')
    change = rng.randint(*live.EDIT)
    clocks = dict(early=change+rng.randint(*live.EARLY), sampled=change+rng.randint(*live.LATE), final=change+live.WIDTH)
    original = collect(family, law, change, seed, ARMS[0])
    result = dict(task=family, family=family, law=law, draw=draw, switch=change, clocks=clocks)
    if original['refused']:
        return dict(result, arms=dict.fromkeys(ARMS, original))
    baseline = summarize(family, law, seed, original, change, clocks)
    attempts = original['attempts']
    eligible = (len(attempts) > 1 and attempts[0]['approved']
                and attempts[0]['rules'][0][0][0] == repair.producer.TAG)
    arms = {ARMS[0]: baseline}
    for arm in ARMS[1:]:
        arms[arm] = summarize(family, law, seed, collect(family, law, change, seed, arm), change, clocks) if eligible else baseline
        if arms[arm]['trials'][:1] != baseline['trials'][:1]:
            raise ValueError('matched repair arms must share initial discovery and admission')
    return dict(result, arms=arms)


def cell(rows, arm):
    with patch.multiple(live, ARMS=ARMS, REFUSAL=REFUSAL):
        result = live.cell(rows, arm)
    if result['family'] == REFUSAL:
        return result
    outcomes = [row['arms'][arm] for row in rows]
    initial = [outcome['trials'][0] for outcome in outcomes if outcome['trials']]
    revised = [trial for row, outcome in zip(rows, outcomes, strict=True) for trial in outcome['trials'][1:]
               if trial['start'] >= row['switch']]
    result.update(initial_adaptive=sum(trial['approval'] and trial['rule_tag'] == repair.producer.TAG for trial in initial),
                  initial_role_checks=sum(bool((trial['cold_evidence'] or {}).get('readout_validated')) for trial in initial),
                  checked_archives=sum(bool(trial['checks']) for trial in revised),
                  rejected_archives=sum(bool(trial['checks']) and trial['revalidation'] != 'retained' for trial in revised),
                  post_edit_reuses=sum(trial['reused'] and trial['approval'] for trial in revised),
                  searched_bindings=sum(trial['bank'] for trial in revised),
                  repair_fit_charge=mean(trial['fit_charge'] for trial in revised) if revised else None,
                  repair_audit_charge=mean(trial['audit_charge'] for trial in revised) if revised else None)
    for phase in ('early', 'sampled', 'final'):
        result[f'{phase}_lift_over_role_refit'] = bounded_lower([
            row['arms'][arm]['scores'][phase]['gain'] - row['arms'][repair.REFIT]['scores'][phase]['gain']
            for row in rows])
    return result


def verdict(cells):
    ordinary = [row for row in cells if row['arm'] == repair.REBIND and row['family'] != REFUSAL]
    target = [row for row in ordinary if NOMINATIONS[row['family']] == row['law']]
    production = [row for row in ordinary if row['law'] in REGIMES]
    recoded, = [row for row in ordinary if row['family'] == DIAGNOSIS and row['law'] == 'observation']
    controls = [row for row in cells if row['family'] == REFUSAL]
    gates = dict(
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in target),
        early_lift=all(row['early_lift'] >= .10 for row in target),
        same_budget_binding_lift=any(row['early_lift_over_role_refit'] >= .08 for row in target),
        recovery_speed=all(row['delay_saved_lower'] >= 2048 for row in target),
        preservation=all(row['final_lift'] >= -.05 for row in production),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in ordinary),
        recoding=recoded['checked_archives'] >= 400 and recoded['rejected_archives'] == recoded['checked_archives']
                 and not recoded['post_edit_reuses'],
        stationary_alarm=all(row['alarm_upper'] <= .05 for row in production if row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == 0 for row in ordinary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls),
    )
    return dict(gates=gates, passed=all(gates.values()))


def signature():
    diagnosis.lock()
    inspection.lock()
    return {name: harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered report-binding comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered report repair condition')
    return [(family, law, draw) for draw in ((ENGINEERING,) if engineering else DRAWS[shard::SHARDS])]


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
