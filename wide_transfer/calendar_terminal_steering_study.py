"""Compare terminal coverage with imputed and robust successor models."""

from hashlib import sha256
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import calendar_terminal_steering as calendar
from wide_transfer import terminal_outcome_steering_study as earlier
from wide_transfer import terminal_structure_external_panel as settlement
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


RESERVE, SETTLEMENT, SWITCHBOARD, REFUSAL = earlier.RESERVE, settlement.tasks.LOCK, earlier.SWITCHBOARD, settlement.REFUSAL
FAMILIES = {RESERVE: earlier.external, SWITCHBOARD: earlier.external, SETTLEMENT: settlement, REFUSAL: settlement}
LEGACY = 'separated_additive_model'
FULL = 'full_calendar'
ARMS = LEGACY, FULL, calendar.STAY, calendar.LOWER
TAG = 'calendar_terminal_outcome'
PRIMARY_LAWS = 'stationary', 'dynamics', 'objective', 'actions'
SHARDS, SHORT_SCOUTS = 4, 12
DRAWS, ENGINEERING = tuple(range(2041000, 2041512)), 2040999
LOCK = ROOT/'wide_transfer/calendar-terminal-steering-lock.json'
SOURCES = (
    'WIDE_TRANSFER_CALENDAR_TERMINAL_STEERING.md', '.github/workflows/wide-transfer-calendar-terminal-steering.yml',
    'wide_transfer/calendar_terminal_steering.py', 'wide_transfer/calendar_terminal_steering_study.py',
    'wide_transfer/terminal-structure-qualification-lock.json', 'wide_transfer/terminal-structure-external-panel-verdict.json',
    'wide_transfer/terminal-outcome-steering-lock.json', 'wide_transfer/terminal-outcome-steering-verdict.json',
)
base, entry, cli, harness = earlier.base, earlier.entry, earlier.cli, earlier.harness


def laws(family):
    return FAMILIES[family].regimes(family)


def episodes(family, law, switch, seed):
    return FAMILIES[family].Episodes(family, law, switch, seed)


def reference(world):
    return base.Reference(FAMILIES[world.family].reference(world),
                          lambda reading: reading[0] if isinstance(reading, tuple) else reading)


def ceiling(family, law):
    return FAMILIES[family].ceiling(family, law)


SERVICE = SimpleNamespace(Episodes=episodes, reference=reference, ceiling=ceiling)


def restore(reference_policy, horizon, rules, *, evidence=False):
    tag, _, program = rules[0][0]
    if tag == TAG:
        return base.DeadlineController(calendar.Policy(reference_policy, program, evidence))
    return earlier.restore(reference_policy, horizon, rules, evidence=evidence)


def scout(world, capability, seed):
    reset = base.authenticated_reset
    histories, receipts = [], []

    def capture(*args, **kwargs):
        rollout, raw, cost, valid = reset(*args, **kwargs)
        words = rollout.observation[0], *(outcome.observation[0] for _, _, outcome in rollout.trace)
        histories.append(tuple((age, words[age], command, words[age+1])
                               for age, (_, command, _) in enumerate(rollout.trace)))
        receipts.append((raw, cost, valid))
        return rollout, raw, cost, valid

    with patch.object(base, 'authenticated_reset', capture):
        legacy, objective, prior, support, proof = earlier.scout(world, capability, seed)
    commands = tuple(sorted(set(capability.allowed_commands) - {world.interface.fallback}))
    if world.spent != sum(cost for _, cost, _ in receipts):
        raise ValueError('the common scout stream must be fully charged')

    def model_and_goal(quota):
        evidence = receipts[:quota]
        valid = len(evidence) == quota and all(raw >= world.baseline and verified for raw, _, verified in evidence)
        model, info = (), dict(model='incomplete_records')
        if valid:
            model, info = calendar.fit(histories[:quota], commands, capability.substitute, quota=quota)
        goal = None
        if model:
            width, size, *_ = model
            goal = next((history[-1][3]//width for history, (raw, _, _) in zip(histories[:quota], evidence, strict=True)
                         if raw > world.baseline and history and history[-1][3]//width < size), None)
        return model, goal, info, valid

    fingerprint = sha256(repr((histories, receipts)).encode()).hexdigest()
    limited_support = {(reading, command) for trace in histories[:SHORT_SCOUTS] for _, reading, command, _ in trace}
    return dict(legacy=legacy, objective=objective, prior=prior, support=support, proof=proof, fingerprint=fingerprint,
                full=model_and_goal(earlier.method.SCOUTS), limited=model_and_goal(SHORT_SCOUTS),
                limited_charge=sum(cost for _, cost, _ in receipts[:SHORT_SCOUTS]), limited_support=limited_support)


def program(mode, model, target):
    if mode == LEGACY:
        return (((earlier.TAG, mode, (model, target)), ()),)
    continuation = calendar.LOWER if mode == FULL else mode
    return (((TAG, mode, (model, target, continuation)), ()),)


def query(world, capability, seed, mode, model):
    if mode == LEGACY:
        width, _, _, size, _ = model
    else:
        width, size, *_ = model
    targets = Random(f'{seed}:terminal-outcomes').sample(range(size), min(size, earlier.method.SEARCH_LIMIT))
    checked = base.CheckedTrials(base.EvidenceEpisodes(world, world.read_before_action))
    reference_policy = reference(world)
    receipts, candidate = [], None
    with patch.object(world, 'discovery_scope', True):
        for target in targets:
            rules = program(mode, model, target)
            actor = restore(reference_policy, world.interface.horizon, rules, evidence=True)
            trial, raw, cost, authentic = base.authenticated_reset(
                world, checked, actor, capability.catalogue.ordinary, world.baseline, lambda _: world.raw)
            last = trial.trace[-1][2].observation if trial.trace else trial.observation
            word = last[0]
            complete = len(trial.trace) >= world.interface.horizon - 1
            reached = word//width if complete and type(word) is int and 0 <= word < size*width else None
            root = trial.observation[0]
            interval = None
            if mode != LEGACY and authentic and type(root) is int and 0 <= root < size*width:
                choices = actor.representation.controls
                lower, upper = calendar.target_interval(model, target, choices)
                interval = tuple(float(values[root//width]) for values in (lower, upper))
            receipts.append((target, reached, raw, cost, authentic, interval))
            if not authentic or raw < world.baseline:
                break
            if reached is not None and raw > world.baseline:
                candidate = reached
                break
    if world.discovery_scope or any(world.discovery_strata) or world.spent != sum(row[3] for row in receipts):
        raise ValueError('the endpoint search must retain its charged neutral scope')
    valid = all(row[4] and row[2] >= world.baseline for row in receipts)
    return candidate, tuple(receipts), valid


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-calendar-outcomes:{family}:{draw}'
    header = dict(task=family, family=family, law=law, draw=draw)
    world = episodes(family, law, 0, f'{seed}:source')
    try:
        cap = world.pressure_capability()
        if cap is None or not world.interface.can_preserve_retreat or not base.scope.available_scope(cap.catalogue):
            return dict(header, arms=dict.fromkeys(ARMS, dict(refused=True, charged=world.spent)))
        source = scout(world, cap, seed)
        charged = world.spent
    finally:
        world.close()

    outcomes = {}
    for mode in ARMS:
        if source['legacy'] and mode == FULL:
            outcomes[mode] = outcomes[LEGACY]
            continue
        valid, screens = source['proof']['valid'], ()
        if mode in (LEGACY, FULL):
            model, discovered = (source['legacy'], source['objective']) if mode == LEGACY else source['full'][:2]
            used, support, prior = charged, source['support'], source['prior']
        else:
            model, discovered = source['limited'][:2]
            used, support, prior = source['limited_charge'], source['limited_support'], ()
            valid = source['limited'][3]
        if model and discovered is None and valid:
            current = episodes(family, law, 0, f'{seed}:screen')
            try:
                discovered, screens, valid = query(current, current.pressure_capability(), seed, mode, model)
                used += current.spent
            finally:
                current.close()
        rules = (program(mode, model, discovered) if discovered is not None else prior) if valid else ()
        with (patch.object(entry, 'restore', restore),
              patch.object(earlier.geometry.pressure, 'RESET_REPEATS', earlier.geometry.STRESS_REPEATS),
              patch.multiple(earlier.displacement, SERVICE=SERVICE, FAMILIES=FAMILIES, episodes=episodes)):
            assessed = earlier.displacement.assessed_support(family, law, seed, rules, used, support)
        audit = assessed.pop('audit')
        outcomes[mode] = dict(assessed, status=audit['status'] if valid else 'mode_mismatch', valid=valid,
                              positive=int(discovered is not None), routes=int(bool(rules)), proposed=model is not None,
                              goal=discovered, screens=screens, acquisition=charged if mode in (LEGACY,FULL)
                              else source['limited_charge'])
    return dict(header, arms=outcomes, source=source['fingerprint'], full_fit=source['full'][2],
                limited_fit=source['limited'][2])


def signature():
    earlier.seal()
    settlement.lock()
    return {name: harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered calendar comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def cell(rows, arm):
    scorer = earlier.scorer
    with patch.multiple(scorer, FULL=LEGACY, PARITY=calendar.STAY, REFUSAL=REFUSAL):
        result = scorer.cell(rows, arm)
    if result['family'] == REFUSAL:
        return dict(result, refusal_upper=upper_binomial(result['draws']-result['refused'], result['draws'], .00005))
    records = [row['arms'][arm] for row in rows]
    result.update(goal_draws=sum(record['goal'] is not None for record in records),
                  proposed=sum(record['proposed'] for record in records),
                  mean_screen_count=mean(len(record['screens']) for record in records),
                  mean_endpoints=mean(len({row[1] for row in record['screens'] if row[1] is not None})
                                      for record in records),
                  assessed_actions=sum(record['assessed_actions'] for record in records),
                  unsupported_deviations=sum(record['unsupported_deviations'] for record in records),
                  mean_unknown_effects=mean(row['full_fit' if arm in (LEGACY,FULL) else 'limited_fit'].get(
                      'unknown_effects', 0) for row in rows),
                  mean_source_charge=mean(row['acquisition'] for row in records))
    forecasts = [(screen[0] == screen[1], *screen[5]) for record in records for screen in record['screens']
                 if screen[5] is not None]
    result.update(forecasted_screens=len(forecasts),
                  realized_target_rate=mean(row[0] for row in forecasts) if forecasts else None,
                  mean_forecast_lower=mean(row[1] for row in forecasts) if forecasts else None,
                  mean_forecast_upper=mean(row[2] for row in forecasts) if forecasts else None)
    result['goal_lift_over_stay'] = bounded_lower([int(record['goal'] is not None)-
                                                  int(row['arms'][calendar.STAY]['goal'] is not None)
                                                  for row, record in zip(rows, records, strict=True)])
    return result


def verdict(cells):
    primary = [row for row in cells if row['arm'] == FULL and row['family'] != REFUSAL]
    limited = [row for row in cells if row['arm'] == calendar.LOWER and row['family'] != REFUSAL]
    target = [row for row in primary if row['family'] == SETTLEMENT and row['law'] in PRIMARY_LAWS]
    short_target = [row for row in limited if row['family'] == SETTLEMENT and row['law'] in PRIMARY_LAWS]
    secondary = [row for row in primary if row not in target]
    controls = [row for row in cells if row['family'] == REFUSAL]
    gates = dict(joint_80=len(target) == len(PRIMARY_LAWS) and all(row['joint_80'] for row in target),
                 gain_lift=all(row[f'lift_over_{LEGACY}'] >= .15 for row in target),
                 limited_gain_lift=all(row[f'lift_over_{calendar.STAY}'] >= .10 for row in short_target),
                 limited_joint_80=all(row['joint_80'] for row in short_target),
                 preservation=all(row[f'lift_over_{LEGACY}'] >= -.05 for row in secondary),
                 scope=all(row['scope_failures'] == 0 for row in primary+limited),
                 harm=all(row['unconditional_upper'] <= .05 and
                          (row['conditional_upper'] is None or row['conditional_upper'] <= .05)
                          for row in primary+limited),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in controls))
    return dict(gates=gates, passed=all(gates.values()))


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
