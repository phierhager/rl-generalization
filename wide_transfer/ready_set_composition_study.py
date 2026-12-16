"""Compare exact observation lookup and composing shared local command rules."""

from hashlib import sha256
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import adaptive_history_external_panel as earlier
from wide_transfer import pending_event_study as base
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import ready_set_composition as learner
from wide_transfer import structured_history_external_panel as latest
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.verify import ROOT


LITERAL, COMPOSE = learner.LITERAL, learner.COMPOSE
ARMS = LITERAL, COMPOSE
REFUSAL, TARGET = latest.REFUSAL, latest.tasks.SCHEDULE
FAMILIES = {**dict.fromkeys(latest.FAMILIES, latest), earlier.tasks.ASSEMBLY: earlier}
SHARDS = base.SHARDS
DRAWS, ENGINEERING = tuple(range(2015200, 2015712)), 2015799
PRESSURE_REPEATS = 16
LOCK = ROOT / 'wide_transfer/ready-set-composition-lock.json'
SOURCES = (
    'WIDE_TRANSFER_READY_SET_COMPOSITION.md', '.github/workflows/wide-transfer-ready-set-composition.yml',
    'wide_transfer/ready_set_composition.py', 'wide_transfer/ready_set_composition_study.py',
    'wide_transfer/structured-history-external-lock.json', 'wide_transfer/structured-history-external-panel-verdict.json',
    'wide_transfer/planned-pressure-lock.json', 'wide_transfer/relational-preview-lock.json',
    'wide_transfer/adaptive-history-external-lock.json', 'wide_transfer/pending_event_study.py',
    'wide_transfer/readout_decision_selection.py', 'wide_transfer/sequential_readout_entry.py',
)


def laws(family):
    design = FAMILIES[family]
    return design.regimes(family) if family == REFUSAL else ('stationary', design.NOMINATIONS[family], *base.scope.ADVERSE)


def episodes(family, law, switch, seed):
    return FAMILIES[family].Episodes(family, law, switch, seed)


def reference(world):
    return Reference(FAMILIES[world.family].reference(world), learner.raw_reading)


def ceiling(family, law):
    return FAMILIES[family].ceiling(family, law)


SERVICE = SimpleNamespace(Episodes=episodes, reference=reference, ceiling=ceiling)


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, mode, program), _ = rules[0]
    if tag != 'checked_ready_set':
        raise ValueError('admission requires the registered checked ready-set program')
    return DeadlineController(learner.Policy(reference, program, mode, evidence))


def assessed_support(family, law, seed, rules, charge, support):
    assessment = None
    actions, deviations, novel = 0, 0, 0
    reset = entry.authenticated_reset

    def identify(family, law, switch, seed):
        nonlocal assessment
        world = episodes(family, law, switch, seed)
        if seed.endswith(':assessment'):
            assessment = world
        return world

    def record(world, *args, **kwargs):
        nonlocal actions, deviations, novel
        trial, value, used, valid = reset(world, *args, **kwargs)
        if world is assessment and valid:
            reference = FAMILIES[family].reference(world)
            reading = learner.raw_reading(trial.observation)
            context = reference.representation.start(reading)
            for remaining, action, outcome in trial.trace:
                actions += action != reference.fallback
                if action != reference.fallback and action != reference.action(context, remaining):
                    deviations += 1
                    novel += (reading, action) not in support
                reading = learner.raw_reading(outcome.observation)
                context = reference.representation.advance(context, action, reading)
        return trial, value, used, valid

    with (patch.object(SERVICE, 'Episodes', identify), patch.object(entry, 'authenticated_reset', record)):
        result = entry.admit_and_assess(SERVICE, family, law, seed, rules, charge)
    return dict(result, assessed_actions=actions, deviations=deviations, unsupported_deviations=novel)


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-checked-ready-set:{family}:{draw}'
    world = episodes(family, law, 0, f'{seed}:fit')
    try:
        capability = world.pressure_capability()
        if (capability is None or not world.interface.can_preserve_retreat
                or not base.scope.available_scope(capability.catalogue)):
            return dict(task=family, family=family, law=law, draw=draw,
                        arms={arm: dict(refused=True, charged=world.spent) for arm in ARMS})
        native = FAMILIES[family].reference(world)
        program, charge, valid, scouts, probes = learner.acquire(world, native, capability, world.baseline, seed)
    finally:
        world.close()

    samples = {}
    support = {(reading, action) for reading, action, *_ in probes}
    with (patch.object(entry, 'restore', restore),
          patch.object(entry.entry.admission, 'RESET_REPEATS', PRESSURE_REPEATS)):
        for arm in ARMS:
            rules = ((('checked_ready_set', arm, program), ()),) if program is not None else ()
            assessed = assessed_support(family, law, seed, rules, charge, support)
            admission = assessed.pop('audit')
            samples[arm] = dict(assessed, valid=valid, status=admission['status'], routes=int(bool(rules)),
                                positive=sum(report[3] > assessed['floor'] for report in probes), bank=int(bool(rules)))
    receipt = sha256(repr((scouts, probes, program)).encode()).hexdigest()
    return dict(task=family, family=family, law=law, draw=draw, arms=samples,
                source=receipt, probe_draws=len(probes), scope_charge=charge)


def signature():
    latest.lock()
    earlier.lock()
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the prospective local command composition comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('the record requires a registered family and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def cell(rows, arm):
    with patch.multiple(base, UNORDERED=LITERAL, REFUSAL=REFUSAL):
        summary = base.cell(rows, arm)
    if summary['family'] != REFUSAL:
        summary['mean_probe_draws'] = sum(row['probe_draws'] for row in rows) / len(rows)
        summary['mean_acquisition_charge'] = sum(row['scope_charge'] for row in rows) / len(rows)
        summary['assessed_actions'] = sum(row['arms'][arm]['assessed_actions'] for row in rows)
        summary['deviations'] = sum(row['arms'][arm]['deviations'] for row in rows)
        summary['unsupported_deviations'] = sum(row['arms'][arm]['unsupported_deviations'] for row in rows)
    return summary


def verdict(cells):
    with patch.multiple(base, UNORDERED=LITERAL, ORDERED=COMPOSE, REFUSAL=REFUSAL, TARGET=TARGET):
        result = base.verdict(cells)
    result['gates']['composition_lift'] = result['gates'].pop('ordering_lift')
    return result


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
