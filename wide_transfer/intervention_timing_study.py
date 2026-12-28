"""Compare using a verified reply's timing or its presence at commitment."""

from hashlib import sha256
from itertools import product
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import intervention_timing_memory as learner
from wide_transfer import pending_event_study as base
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection as entry
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import recurrent_pressure_admission_development as pressure
from wide_transfer import structured_history_external_panel as earlier
from wide_transfer import validated_structure_external_panel as latest
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.verify import ROOT


PRESENCE, TIMING = learner.PRESENCE, learner.TIMING
ARMS = PRESENCE, TIMING
TARGET, REFUSAL = latest.tasks.LATENCY, latest.REFUSAL
FAMILIES = {TARGET: latest, REFUSAL: latest, latest.tasks.INTERVALS: latest,
            earlier.tasks.FUSION: earlier, earlier.tasks.THERMAL: earlier}
SHARDS, STRESS_REPEATS = base.SHARDS, 16
DRAWS, ENGINEERING = tuple(range(2021200,2021712)), 2021799
LOCK = ROOT / 'wide_transfer/intervention-timing-memory-lock.json'
SOURCES = (
    'WIDE_TRANSFER_INTERVENTION_TIMING_MEMORY.md', '.github/workflows/wide-transfer-intervention-timing-memory.yml',
    'wide_transfer/intervention_timing_memory.py', 'wide_transfer/intervention_timing_study.py',
    'wide_transfer/validated-structure-external-lock.json', 'wide_transfer/validated-structure-external-panel-verdict.json',
    'wide_transfer/validated-structure-external-information-bounds.csv',
    'wide_transfer/delayed-numeric-planning-verdict.json', 'wide_transfer/readout_decision_selection.py',
)


def laws(family):
    design = FAMILIES[family]
    if family == REFUSAL:
        return design.regimes(family)
    ordinary = ('stationary', design.NOMINATIONS[family])
    if family == TARGET:
        ordinary += ('observation',)
    return (*ordinary, *base.scope.ADVERSE)


def episodes(family, law, switch, seed):
    return FAMILIES[family].Episodes(family, law, switch, seed)


def reference(world):
    return FAMILIES[world.family].reference(world)


def ceiling(family, law):
    return FAMILIES[family].ceiling(family, law)


def service_reference(world):
    return Reference(reference(world), learner.token)


SERVICE = SimpleNamespace(Episodes=episodes, reference=service_reference, ceiling=ceiling)


def restore(reference, _horizon, rules, *, evidence=False):
    tag, mode, response, choices = rules[0][0]
    if tag != 'checked_response_latency':
        raise ValueError('the payoff audit requires a checked response-latency program')
    return DeadlineController(learner.Policy(reference, response, choices, mode))


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-intervention-timing:{family}:{draw}'
    world = episodes(family, law, 0, f'{seed}:source')
    header = dict(task=family, family=family, law=law, draw=draw)
    try:
        capability = world.pressure_capability()
        if (capability is None or not world.interface.can_preserve_retreat
                or not base.scope.available_scope(capability.catalogue)):
            return dict(header, arms={arm:dict(refused=True, charged=world.spent) for arm in ARMS})
        response, used, valid, receipts = learner.acquire(world, reference(world), capability, world.baseline, seed)
    finally:
        world.close()
    acquisition = sha256(repr((response, receipts)).encode()).hexdigest()
    arms = {}
    with (patch.object(entry, 'restore', restore),
          patch.object(pressure, 'RESET_REPEATS', STRESS_REPEATS)):
        for arm in ARMS:
            checked, charge, evidence, choices = valid, 0, (), None
            if response is not None and valid:
                world = episodes(family, law, 0, f'{seed}:screen')
                try:
                    choices, charge, checked, evidence = learner.screen(
                        world, reference(world), world.pressure_capability(), world.baseline, response, arm, seed)
                finally:
                    world.close()
            rules = ((('checked_response_latency', arm, response, choices), ()),) if choices else ()
            assessed = entry.admit_and_assess(SERVICE, family, law, seed, rules, used + charge)
            audit = assessed.pop('audit')
            arms[arm] = dict(assessed, valid=checked, status=audit['status'], bank=int(response is not None),
                             positive=sum(value > assessed['floor'] for _, value, _, _ in evidence),
                             routes=int(bool(rules)), latency_split=response.split if response else None,
                             source_charge=used, screen_charge=charge)
    return dict(header, arms=arms, source_sha256=acquisition)


def signature():
    latest.lock()
    earlier.lock()
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the prospective intervention-timing comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('use the registered family and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def cell(rows, arm):
    with patch.multiple(base, UNORDERED=PRESENCE, REFUSAL=REFUSAL):
        report = base.cell(rows, arm)
    if report['family'] != REFUSAL:
        chosen = [row['arms'][arm] for row in rows]
        report['mean_source_charge'] = mean(item['source_charge'] for item in chosen)
        report['mean_screen_charge'] = mean(item['screen_charge'] for item in chosen)
    return report


def verdict(cells):
    with patch.multiple(base, UNORDERED=PRESENCE, ORDERED=TIMING, REFUSAL=REFUSAL, TARGET=TARGET):
        result = base.verdict(cells)
    result['gates']['timing_lift'] = result['gates'].pop('ordering_lift')
    return result


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()
