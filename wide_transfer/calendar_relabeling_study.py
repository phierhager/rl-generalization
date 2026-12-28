"""Test recovery of terminal steering after an arbitrary public readout recoding."""

from hashlib import sha256
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import calendar_terminal_steering_study as calendar
from wide_transfer import categorical_calendar_steering as quotient
from wide_transfer import live_terminal_repair_study as live
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


FAMILIES, SETTLEMENT, REFUSAL = calendar.FAMILIES, calendar.SETTLEMENT, calendar.REFUSAL
ARMS = 'numeric_terminal_repair', 'categorical_terminal_repair'
FIT_CHARGE, SHARDS = 22528, 4
DRAWS, ENGINEERING = tuple(range(2045000, 2045512)), 2044999
LOCK = ROOT/'wide_transfer/calendar-relabeling-lock.json'
SOURCES = (
    'WIDE_TRANSFER_CALENDAR_RELABELING.md', '.github/workflows/wide-transfer-calendar-relabeling.yml',
    'wide_transfer/categorical_calendar_steering.py', 'wide_transfer/calendar_relabeling_study.py',
    'wide_transfer/calendar-terminal-steering-lock.json', 'wide_transfer/calendar-terminal-steering-verdict.json',
    'wide_transfer/live_terminal_repair_study.py', 'wide_transfer/sequential_readout_entry.py',
    'wide_transfer/recurrent_failure_budget_development.py',
)
base, harness, cli = calendar.base, calendar.harness, calendar.cli
service, admission = live.service, live.admission


def restore(reference, horizon, rules, *, evidence=False):
    (tag, _, model), _ = rules[0]
    if tag == quotient.TAG:
        return base.DeadlineController(quotient.Policy(reference, model, evidence))
    return calendar.restore(reference, horizon, rules, evidence=evidence)


def collect_source(world, capability, seed, floor, score):
    fallback = world.interface.fallback
    commands = tuple(sorted(set(capability.allowed_commands)-{fallback}))
    source = base.DeadlineController(base.exploration.Nonrepeating(commands, fallback, f'{seed}:probes'))
    reader = base.CheckedTrials(base.EvidenceEpisodes(world, world.read_before_action))
    histories, reports, evidence = [], [], []
    with patch.object(world, 'discovery_scope', True):
        for _ in range(calendar.earlier.method.SCOUTS):
            trial, raw, cost, verified = base.authenticated_reset(
                world, reader, source, capability.catalogue.ordinary, floor, score)
            reports.append((None, raw, cost, verified))
            if not verified or raw < floor:
                break
            words = trial.observation[0], *(step.observation[0] for _, _, step in trial.trace)
            assigned = tuple(command for _, command, _ in trial.trace)
            histories.append(tuple((age, words[age], command, words[age+1]) for age, command in enumerate(assigned)))
            evidence.append((words, assigned, (raw-floor)/(1.-floor)))
    prior = ()
    verified = len(histories) == calendar.earlier.method.SCOUTS
    if verified and any(gain > 0. for _, _, gain in evidence):
        graph, reward = base.planning.fit(evidence, fallback)
        table = base.planning.plan(graph, reward, 12)
        prior = (((base.TAG, base.LONG, table), ()),) if table else ()
    return commands, prior, tuple(histories), tuple(reports), verified


def goal_program(kind, model, goal):
    if kind == quotient.TAG:
        return (((quotient.TAG, 'label_invariant', (model, goal)), ()),)
    return calendar.program(kind, model, goal)


def endpoint(kind, model):
    if kind == quotient.TAG:
        _, chart = model
        locations = {word: index for word, index, _ in chart}
        return len(set(locations.values())), locations.get
    if kind == calendar.LEGACY:
        width, _, _, states, _ = model
    else:
        width, states, *_ = model
    return states, lambda word: word//width if type(word) is int and 0 <= word < width*states else None


def seek_goal(world, reference, capability, deadline, seed, floor, score, kind, model):
    states, index = endpoint(kind, model)
    order = Random(f'{seed}:terminal-outcomes').sample(range(states), min(states, calendar.earlier.method.SEARCH_LIMIT))
    reader = base.CheckedTrials(base.EvidenceEpisodes(world, world.read_before_action))
    cap, tests, goal = world.interface.horizon+1, [], None
    with patch.object(world, 'discovery_scope', True):
        for target in order:
            if world.spent+cap > deadline:
                break
            actor = restore(reference, world.interface.horizon, goal_program(kind, model, target), evidence=True)
            trial, raw, charge, verified = base.authenticated_reset(
                world, reader, actor, capability.catalogue.ordinary, floor, score)
            reached = index(trial.trace[-1][2].observation[0]) if len(trial.trace) >= cap-2 else None
            tests.append((target, raw, charge, verified, reached))
            if not verified or raw < floor:
                break
            if reached is not None and raw > floor:
                goal = reached
                break
    return goal, tuple(tests)


def build(native, reference, capability, deadline, seed, floor, score, *, arm):
    start, cap = native.spent, native.interface.horizon+1
    proof = dict(start=start, fit_charge=0, model='fit_budget', revalidation='none',
                 reused=False, goal=None, checks=(), source=(), searches=())
    if start+calendar.earlier.method.SCOUTS*cap > deadline:
        return (), 'complete', proof
    commands, prior, histories, source, verified = collect_source(native, capability, seed, floor, score)
    proof.update(source=source, source_hash=sha256(repr(histories).encode()).hexdigest())
    kind, model, goal, diagnostics = calendar.LEGACY, (), None, dict(model='incomplete_evidence')
    if verified:
        model, diagnostics = calendar.earlier.method.fit(histories, commands, capability.substitute)
    if verified and not model:
        kind = calendar.FULL
        model, diagnostics = calendar.calendar.fit(histories, commands, capability.substitute)
    if verified and not model and arm == ARMS[1]:
        kind = quotient.TAG
        model, diagnostics = quotient.fit(histories, commands, capability.substitute)
    if verified and model:
        _, index = endpoint(kind, model)
        goal = next((state for history, (_, raw, _, _) in zip(histories, source, strict=True)
                     if history and raw > floor and (state := index(history[-1][3])) is not None), None)
        if goal is None:
            goal, searches = seek_goal(native, reference, capability, deadline, seed, floor, score, kind, model)
            proof.update(searches=searches, tested=sum(target == reached for target, _, _, _, reached in searches))
        verified &= all(verified and raw >= floor for _, raw, _, verified, _ in proof['searches'])
    proof.update(model=kind if model else diagnostics['model'], evidence=diagnostics, goal=goal,
                 fit_charge=native.spent-start)
    if not verified:
        return (), 'mode_mismatch', proof
    rules = goal_program(kind, model, goal) if goal is not None and model else prior
    return ((0., rules[0][0][0], rules),) if rules else (), 'complete', proof


def collect(family, law, change, seed, arm):
    world = calendar.episodes(family, law, change, seed)
    try:
        capability = world.pressure_capability()
        if capability is None or not world.interface.can_preserve_retreat or not base.scope.available_scope(capability.catalogue):
            return dict(refused=True, spent=world.spent)
        reference, floor, cap = calendar.reference(world), world.baseline, world.interface.horizon+1

        def fit(native, reference, capability, deadline, current, floor, score):
            return build(native, reference, capability, deadline, current, floor, score, arm=arm)

        def certify(native, checked, reference, capability, proposal, floor, score, current, *, reset):
            ticket, audit = admission.short_admission(native, checked, reference, capability, proposal,
                                                       floor, score, current, reset=reset)
            admission.verify_admission(audit, capability, floor, cap, current)
            return ticket, audit

        with (live.fault_clock(world), patch.multiple(service, short_admission=certify, FIT_CHARGE=FIT_CHARGE),
              patch.multiple(admission.admission, RESET_REPEATS=live.STRESS, control=restore)):
            result = service.run(world, reference, seed, floor, lambda _: world.raw, arm, build=fit,
                                 entry_reset=live.authenticated_reset, limits=live.RETAINED_LEASE_RISKS, after_loss=False)
        for attempt in result['attempts']:
            evidence = attempt['fitted']
            entries = (*evidence['source'], *evidence['searches'])
            if (sum(row[2] for row in entries) != evidence['fit_charge'] or evidence['start'] != attempt['start']
                    or any(not 1 <= row[2] <= cap for row in entries)):
                raise ValueError('terminal recoding repair must charge all source and target queries')
        if world.discovery_scope or any(world.discovery_strata):
            raise ValueError('terminal discovery must restore ordinary and challenge scope')
        return result
    finally:
        world.close()


def score(family, law, seed, rules):
    if not rules:
        return dict(gain=0., raw_loss=False, valid=True)
    world = calendar.episodes(family, law, 0, f'{seed}:assess')
    try:
        reference, cap, floor = calendar.reference(world), world.pressure_capability(), world.baseline
        reader = base.CheckedTrials(base.EvidenceEpisodes(world, world.read_before_action))
        actor = restore(reference, world.interface.horizon, rules, evidence=True)
        outcomes = [base.authenticated_reset(world, reader, actor, cap.catalogue.ordinary, floor, lambda _: world.raw)
                    for _ in range(live.ASSESSMENTS)]
        values = [value for _, value, _, _ in outcomes]
        return dict(gain=(mean(values)-floor)/(calendar.ceiling(family, law)-floor),
                    raw_loss=min(values) < floor, valid=all(valid for _, _, _, valid in outcomes))
    finally:
        world.close()


def summarize(family, law, seed, history, change, clocks):
    with patch.object(live, 'score', score):
        result = live.summarize(family, law, seed, history, change, clocks)
    if not history['refused']:
        for trial, attempt in zip(result['trials'], history['attempts'], strict=True):
            trial.update(checked_structure=attempt['fitted'].get('evidence'), audit=attempt['finish']-attempt['audit']['start'])
    return result


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-live-calendar-relabeling:{family}:{draw}'
    rng = Random(f'{seed}:clocks')
    change = rng.randint(*live.EDIT)
    clocks = dict(early=change+rng.randint(*live.EARLY), sampled=change+rng.randint(*live.LATE), final=change+live.WIDTH)
    first = collect(family, law, change, seed, ARMS[0])
    if first['refused']:
        arms = dict.fromkeys(ARMS, first)
    else:
        arms = {ARMS[0]: summarize(family, law, seed, first, change, clocks)}
        may_diverge = any(attempt['fitted']['source'] and attempt['fitted']['model'] not in
                          (calendar.LEGACY, calendar.FULL) and attempt['audit']['status'] != 'mode_mismatch'
                          for attempt in first['attempts'])
        arms[ARMS[1]] = (summarize(family, law, seed, collect(family, law, change, seed, ARMS[1]), change, clocks)
                        if may_diverge else arms[ARMS[0]])
    return dict(task=family, family=family, law=law, draw=draw, switch=change, clocks=clocks, arms=arms)


def check_readout_relabeling():
    def evidence(family):
        world = calendar.episodes(family, 'stationary', 0, 'engineering-relabeling-equivariance')
        try:
            capability = world.pressure_capability()
            commands, _, histories, _, verified = collect_source(
                world, capability, 'engineering-relabeling-equivariance', world.baseline, lambda _: world.raw)
            if not verified:
                raise ValueError('equivariance requires a verified source cohort')
            return histories, commands, capability.substitute
        finally:
            world.close()

    histories, commands, idle = evidence(SETTLEMENT)
    original, proof = quotient.fit(histories, commands, idle)
    words = tuple(dict.fromkeys(word for path in histories for _, before, _, after in path for word in (before, after)))
    identifiers = list(range(1000,1000+len(words)))
    Random('engineering-relabeling-permutation').shuffle(identifiers)
    mapping = dict(zip(words, identifiers, strict=True))
    relabeled = tuple(tuple((age, mapping[before], command, mapping[after]) for age, before, command, after in trail)
                     for trail in histories)
    transformed, checks = quotient.fit(relabeled, commands, idle)
    if not original or not transformed or transformed[0] != original[0] or proof != checks:
        raise ValueError('consistent readout renaming must preserve the checked quotient and calendar')
    expected = {(mapping[word], state, cue) for word, state, cue in original[1]}
    if set(transformed[1]) != expected:
        raise ValueError('each recoded public word must execute the same inferred decision')
    invalid, invalid_checks = quotient.fit(*evidence(calendar.RESERVE))
    if invalid or invalid_checks['model'] != 'conflicting_effect':
        raise ValueError('command pooling must reject incompatible observed successors')


def cell(rows, arm):
    with patch.multiple(live, ARMS=ARMS, REFUSAL=REFUSAL):
        result = live.cell(rows, arm)
    if result['family'] == REFUSAL:
        return result
    candidates = [[trial for trial in row['arms'][arm]['trials'] if trial['model'] == quotient.TAG] for row in rows]
    result.update(categorical_proposals=sum(bool(checked) for checked in candidates),
                  categorical_certificates=sum(any(trial['approval'] for trial in checked) for checked in candidates),
                  post_edit_categorical=sum(any(trial['approval'] and trial['start'] >= row['switch'] for trial in checked)
                                            for row, checked in zip(rows, candidates, strict=True)))
    return result


def verdict(cells):
    primary = [row for row in cells if row['arm'] == ARMS[1] and row['family'] != REFUSAL]
    ordinary = [row for row in primary if row['law'] in REGIMES]
    revised, = [row for row in ordinary if row['family'] == SETTLEMENT and row['law'] == 'observation']
    refusals = [row for row in cells if row['family'] == REFUSAL]
    gates = dict(
        recoded_joint_80=revised['sampled_joint_80'] and revised['final_joint_80'],
        recoded_lift=revised['sampled_lift'] >= .50 and revised['final_lift'] >= .50,
        recoded_structure=revised['post_edit_categorical'] >= 430,
        preservation=all(row['final_lift'] >= -.05 for row in ordinary if row is not revised),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in primary),
        stationary=all(row['alarm_upper'] <= .05 for row in ordinary
                       if row['family'] == SETTLEMENT and row['law'] == 'stationary'),
        scope=all(row['scope_failures'] == 0 for row in primary),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in refusals),
    )
    return dict(gates=gates, passed=all(gates.values()))


def signature():
    calendar.seal()
    return {name: harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered calendar recoding comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(calendar.laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in calendar.laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered terminal recoding condition')
    return [(family, law, draw) for draw in ((ENGINEERING,) if engineering else DRAWS[shard::SHARDS])]


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
