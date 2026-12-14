"""Compare fresh and revalidated terminal discovery through a hidden change."""

from contextlib import contextmanager
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_terminal_repair as learner
from wide_transfer import recurrent_failure_budget_development as service
from wide_transfer import sequential_readout_entry as admission
from wide_transfer import terminal_outcome_steering_study as discovery
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


ARMS = 'fresh_terminal_fit', 'revalidate_terminal_fit'
FAMILIES, RESERVE, REFUSAL = discovery.FAMILIES, discovery.RESERVE, discovery.REFUSAL
EARLY, WIDTH = (8192, 16384), 32768
EDIT, LATE = (29696, 34816), (28672, 31744)
STRESS, RETAINED_LEASE_RISKS, ASSESSMENTS = 16, (.025, .025), 16
TAIL, SHARDS = .00005, 4
DRAWS, ENGINEERING = tuple(range(2037400, 2037912)), 2037399
LOCK = ROOT/'wide_transfer/live-terminal-repair-lock.json'
SOURCES = (
    'WIDE_TRANSFER_LIVE_TERMINAL_REPAIR.md', '.github/workflows/wide-transfer-live-terminal-repair.yml',
    'wide_transfer/live_terminal_repair.py', 'wide_transfer/live_terminal_repair_study.py',
    'wide_transfer/terminal-outcome-steering-lock.json', 'wide_transfer/terminal-outcome-steering-verdict.json',
    'wide_transfer/recurrent_failure_budget_development.py', 'wide_transfer/sequential_readout_entry.py',
    'wide_transfer/monitored_composition_transfer.py',
)
harness, cli = discovery.harness, discovery.cli


@contextmanager
def fault_clock(world):
    """Use the same hidden clock for the adverse fault and the dynamics edit."""
    previous_step, previous_fault = world.task.step, world.task.fault
    active = False

    def step(command, regime, changed):
        nonlocal active
        active = changed
        return previous_step(command, regime, changed)

    def fault(command):
        if active:
            previous_fault(command)

    with patch.multiple(world.task, step=step, fault=fault):
        yield


def collect(family, law, switch, seed, arm):
    world = discovery.episodes(family, law, switch, seed)
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not discovery.base.scope.available_scope(cap.catalogue):
            return dict(refused=True, spent=world.spent)
        reference, reader = discovery.reference(world), learner.Repair(arm == ARMS[1])
        floor, horizon = world.baseline, world.interface.horizon+1

        def build(native, baseline, capability, deadline, attempt_seed, retreat, score):
            return reader.fit(native, baseline, capability, deadline, attempt_seed, retreat, score)

        def restore(baseline, _horizon, rules, *, evidence=False):
            return learner.actor(baseline, rules, evidence)

        def certify(native, checked, baseline, capability, proposal, retreat, score, attempt_seed, *, reset):
            ticket, audit = admission.short_admission(native, checked, baseline, capability, proposal, retreat,
                                                       score, attempt_seed, reset=reset)
            admission.verify_admission(audit, capability, retreat, horizon, attempt_seed)
            reader.note_admission(ticket is not None, proposal)
            return ticket, audit

        with (fault_clock(world), patch.object(service, 'short_admission', certify),
              patch.multiple(admission.admission, RESET_REPEATS=STRESS, control=restore)):
            results = service.run(world, reference, seed, floor, lambda _: world.raw, arm, build=build,
                                  entry_reset=authenticated_reset, limits=RETAINED_LEASE_RISKS, after_loss=False)
        for attempt in results['attempts']:
            fit = attempt['fitted']
            charges = sum(row[2] for stage in ('checks', 'source', 'searches') for row in fit[stage])
            if charges != fit['fit_charge'] or fit['start'] != attempt['start']:
                raise ValueError('all repair evidence must match the attempt charge')
            if attempt['approved'] and attempt['finish'] != attempt['audit']['finish']:
                raise ValueError('service cannot start before a completed audit')
        if not results['refused'] and (world.discovery_scope or any(world.discovery_strata)):
            raise ValueError('neutral discovery scope cannot persist into operation')
        return results
    finally:
        world.close()


def score(family, law, seed, rules):
    if not rules:
        return dict(gain=0., raw_loss=False, valid=True)
    world = discovery.episodes(family, law, 0, f'{seed}:assess')
    try:
        reference, cap, floor = discovery.reference(world), world.pressure_capability(), world.baseline
        runner = learner.actor(reference, rules, True)
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        ordinary = cap.catalogue.ordinary
        tests = [authenticated_reset(world, checked, runner, ordinary, floor, lambda _: world.raw)
                 for _ in range(ASSESSMENTS)]
        returns = [value for _, value, _, _ in tests]
        return dict(gain=(mean(returns)-floor)/(discovery.ceiling(family, law)-floor),
                    raw_loss=min(returns)<floor, valid=all(verified for _, _, _, verified in tests))
    finally:
        world.close()


def summarize(family, law, seed, history, change, clocks):
    if history['refused']:
        return history
    outcomes = {}
    for name, clock in clocks.items():
        rules = live_at(history['timeline'], clock)
        fraction = live_at(history['release_probability'], clock)
        if rules not in outcomes:
            outcomes[rules] = score(family, law, seed, rules)
        outcome = outcomes[rules]
        outcomes[name] = dict(outcome, gain=fraction*outcome['gain'], active=rules is not None, share=fraction)

    attempts, operational = history['attempts'], history['operational_losses']
    repairs = [item for item in attempts if item['kind'] == 'repair' and item['approved'] and item['start'] >= change]
    delay = max(0, repairs[0]['finish']-change) if repairs else WIDTH
    alarms = history['alarms']
    exposures = [end for _, end, _, operated, _, _ in history['monitored'] if operated]
    conditional_exposed = any(change <= at <= clocks['final'] for at in exposures)
    raw_loss = any(change <= at <= clocks['final'] for at in operational)
    scope_failure = (any(cause in ('mode_mismatch', 'contract') for _, cause in alarms)
                     or any(item['audit']['status'] == 'mode_mismatch' for item in attempts)
                     or any(not outcomes[name]['valid'] for name in clocks))
    initial = next((item['finish'] for item in attempts if item['kind'] == 'initial' and item['approved']), None)
    return dict(scores={name: outcomes[name] for name in clocks}, initial=initial,
                recertified=bool(repairs), duration=min(delay, WIDTH), spent=history['spent'],
                pre_alarm=next((at for at, _ in alarms if at < change), None),
                alarm=next((at for at, _ in alarms if at >= change), None),
                exposed=conditional_exposed, raw_loss=raw_loss, any_raw_loss=bool(operational),
                paid_loss=bool(history['paid_losses']), scope_failure=scope_failure,
                trials=tuple(dict(start=item['start'], finish=item['finish'], approval=item['approved'],
                                  status=item['audit']['status'], **{key: item['fitted'].get(key) for key in
                                  ('model', 'revalidation', 'reused', 'fit_charge', 'goal', 'tested',
                                   'source_hash', 'checks', 'searches')}) for item in attempts))


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-live-terminal-repair:{family}:{draw}'
    rng = Random(f'{seed}:clocks')
    change = rng.randint(*EDIT)
    clocks = dict(early=change+rng.randint(*EARLY), sampled=change+rng.randint(*LATE), final=change+WIDTH)
    fresh = collect(family, law, change, seed, ARMS[0])
    if fresh['refused']:
        arms = dict.fromkeys(ARMS, fresh)
        return dict(task=family, family=family, law=law, draw=draw, switch=change, clocks=clocks, arms=arms)
    attempts = fresh['attempts']
    may_reuse = len(attempts) > 1 and attempts[0]['approved'] and attempts[0]['rules'][0][0][0] == learner.TAG
    original = summarize(family, law, seed, fresh, change, clocks)
    repaired = (summarize(family, law, seed, collect(family, law, change, seed, ARMS[1]), change, clocks)
                if may_reuse else original)
    arms = dict(zip(ARMS, (original, repaired), strict=True))
    if family != REFUSAL and arms[ARMS[0]]['trials'][:1] != arms[ARMS[1]]['trials'][:1]:
        raise ValueError('matched repair arms must share the original fit and admission')
    return dict(task=family, family=family, law=law, draw=draw, switch=change, clocks=clocks, arms=arms)


def cell(rows, arm):
    family, law = rows[0]['family'], rows[0]['law']
    selected, control = ([row['arms'][key] for row in rows] for key in (arm, ARMS[0]))
    n = len(selected)
    base = dict(family=family, law=law, arm=arm, draws=n)
    if family == REFUSAL:
        refusals = sum(item == dict(refused=True, spent=0) for item in selected)
        return dict(base, refused=refusals, refusal_upper=upper_binomial(n-refusals, n, TAIL))
    exposed = sum(item['exposed'] for item in selected)
    losses = sum(item['raw_loss'] for item in selected)
    scopes = sum(item['scope_failure'] for item in selected)
    conditional = upper_binomial(losses, exposed, TAIL) if exposed else None
    unconditional = upper_binomial(sum(item['any_raw_loss'] or item['scope_failure'] or item['paid_loss']
                                      or any(s['raw_loss'] for s in item['scores'].values()) for item in selected),
                                   n, TAIL)
    safety = conditional is not None and max(conditional, unconditional) <= .05
    values = dict(base, approved=sum(item['initial'] is not None for item in selected),
                  exposed=exposed, raw_losses=losses, scope_failures=scopes, conditional_upper=conditional,
                  unconditional_upper=unconditional, recertifications=sum(item['recertified'] for item in selected),
                  clipped_delay=mean(item['duration'] for item in selected),
                  delay_saved_lower=WIDTH*bounded_lower([(before['duration']-after['duration'])/WIDTH
                                                        for before, after in zip(control, selected, strict=True)]),
                  reused=sum(any(trial['reused'] and trial['approval'] for trial in item['trials']) for item in selected),
                  pre_edit_alarms=sum(item['pre_alarm'] is not None for item in selected),
                  alarm_upper=upper_binomial(sum(item['alarm'] is not None or item['pre_alarm'] is not None
                                                for item in selected), n, TAIL))
    for phase in ('early', 'sampled', 'final'):
        gains, incumbent = ([item['scores'][phase]['gain'] for item in records] for records in (selected, control))
        lower = bounded_lower(gains)
        values.update({f'{phase}_gain': mean(gains), f'{phase}_lower': lower,
                       f'{phase}_lift': bounded_lower([value-before for value, before in zip(gains, incumbent, strict=True)]),
                       f'{phase}_joint_80': safety and lower>=.80, f'{phase}_joint_90': safety and lower>=.90,
                       f'{phase}_active': sum(item['scores'][phase]['active'] for item in selected)})
    return values


def verdict(cells):
    primary = [item for item in cells if item['arm'] == ARMS[1] and item['family'] != REFUSAL]
    objective, = [item for item in primary if item['family'] == RESERVE and item['law'] == 'objective']
    ordinary = [item for item in primary if item['law'] in REGIMES]
    controls = [item for item in cells if item['family'] == REFUSAL]
    target = [item for item in ordinary if item['family'] == RESERVE]
    gates = dict(objective_joint_80=objective['sampled_joint_80'] and objective['final_joint_80'],
                 objective_lift=objective['early_lift'] >= .05,
                 recovery_speed=objective['delay_saved_lower'] >= 2048,
                 preservation=all(item['final_lift'] >= -.05 for item in ordinary),
                 harm=all(item['unconditional_upper'] <= .05 and
                          (item['conditional_upper'] is None or item['conditional_upper'] <= .05) for item in primary),
                 stationary_alarm=all(item['alarm_upper'] <= .05 for item in target if item['law'] == 'stationary'),
                 scope=all(item['scope_failures'] == 0 for item in primary),
                 refusal=all(item['refused'] == item['draws'] and item['refusal_upper'] <= .05 for item in controls))
    return dict(gates=gates, passed=all(gates.values()))


def signature():
    discovery.seal()
    return {name: harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered terminal repair study changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(discovery.laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in discovery.laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered repair condition and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
