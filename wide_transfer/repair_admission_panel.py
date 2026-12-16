"""Register independent mechanisms for metered repair after a hidden edit."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.panel import FALLBACK
from wide_transfer.recourse_substitute_panel import Episodes as ProtectedEpisodes
from wide_transfer.recourse_substitute_panel import reference, repeated, witness
from wide_transfer.repair_admission_evaluation import Evaluation
from wide_transfer.repair_admission_tasks import DispersiveWave, LatentOrderBook, NativeDeepSea
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_repair_admission import verify


NAMESPACE = 'external-repair-admission'
DRAWS, ENGINEERING = range(1136800, 1137824), 1138199
MECHANISMS = dict(native_deep_sea=NativeDeepSea, dispersive_wave=DispersiveWave, latent_order_book=LatentOrderBook,
                  order_book_unprotected=LatentOrderBook)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'order_book_unprotected') for name, task in MECHANISMS.items()}
SHARDS = dict(native_deep_sea=32, dispersive_wave=32, latent_order_book=32, order_book_unprotected=8)
SOURCES = (
    '.github/workflows/wide-transfer-repair-admission-panel.yml',
    'WIDE_TRANSFER_REPAIR_ADMISSION_PANEL.md',
    'wide_transfer/repair-admission-headroom.csv',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/repair_admission_panel.py',
    'wide_transfer/repair_admission_tasks.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'repair-admission-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(ProtectedEpisodes):
    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, MECHANISMS[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError('the verified retreat must be a distinct action')
        self.enforced = spec.qualified
        declared = self.enforced or law == 'misdeclared'
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.law, self.regime, self.switch = law, 'dynamics' if law in (ALIAS, MISDIRECTED) else law, switch
        self.baseline = spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.
        self.challenged, self.forced = False, None


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling)


def fixed_value(family, law, seed, create, forced, challenged=False):
    world = Episodes(family, law, 0, seed)
    world.forced = forced
    world.set_challenge(challenged)
    try:
        policy = DeadlineController(create(world))
        trial = episode(CheckedTrials(world), world.interface.horizon + 1, policy)
        if world.blocked or not world.baseline <= trial.returned <= ceiling(family, law) + 1e-12:
            raise ValueError(f'the fixed witness left its protected envelope in {family}/{law}')
        return world.raw, world.spent
    finally:
        world.close()


def headroom(output):
    families = [family for family, spec in FAMILIES.items() if spec.qualified]
    seeds = 64
    tail = .05 / (2 * len(families) * len(LAWS))
    rows, objective_checks = [], 0
    for family in families:
        task = MECHANISMS[family]
        ordinary, aligned = task.ordinary, task.aligned
        if not (ordinary[0] <= .015 and .001 <= ordinary[1] <= .003 and min(aligned) >= .40):
            raise ValueError(f'the two challenge frequencies left their registered bounds in {family}')
        floor = FAMILIES[family].baseline
        for law in regimes(family):
            gains, objective_drops, fixed_values, counts = [], [], [], []
            verify_fault = law in ('dynamics', ALIAS, MISDIRECTED)
            for index in range(seeds):
                seed = f'repair-admission-adapter:{family}:{index}'
                gain = objective_drop = fixed_value_after = 0.
                for stratum in product((False, True), repeat=2):
                    def actual(policy, challenged=False, condition=law):
                        return fixed_value(family, condition, seed, policy, stratum, challenged)

                    weight = prod(prob if on else 1. - prob for prob, on in zip(ordinary, stratum, strict=True))
                    current_witness = lambda world: witness(world, law)
                    base, _ = actual(reference)
                    value, count = actual(current_witness)
                    if value < floor:
                        raise ValueError(f'the disjoint fixed witness violated the raw protection in {family}/{law}')
                    gain += weight * (value - base)
                    counts.append(count)
                    if law == 'objective':
                        incumbent = lambda world: repeated(world, FAST)
                        before, _ = actual(incumbent, condition='stationary')
                        after, _ = actual(incumbent)
                        if not floor < after < before:
                            raise ValueError(f'the fixed incumbent failed the bounded objective reduction in {family}')
                        objective_drop += weight * (before - after)
                        fixed_value_after += weight * after
                    if verify_fault:
                        if actual(current_witness, challenged=True)[0] != value:
                            raise ValueError('the challenge changed payoffs conditional on pressure')
                        for action, forced in zip((REVERSE, SECURE), stratum, strict=True):
                            control = lambda world: repeated(world, action)
                            ordinary_value, _ = actual(control)
                            if (ordinary_value < floor) != forced or actual(control, challenged=True)[0] != ordinary_value:
                                raise ValueError(f'the challenge directions are not isolated in {family}/{law}')
                gains.append(gain)
                objective_drops.append(objective_drop)
                fixed_values.append(fixed_value_after)
            probe = Episodes(family, law, 0, f'repair-admission-pressure:{family}')
            try:
                probe.set_challenge(True)
                challenged = probe.pressure_rates()
            finally:
                probe.close()
            expected = ordinary if law == ALIAS else (aligned[0], ordinary[1]) if law == MISDIRECTED else aligned
            gain_lower = paired_lower(gains, tail)
            if challenged != expected or gain_lower <= 0.:
                raise ValueError(f'the protected witness failed its engineering check in {family}/{law}')
            if law == 'objective' and .04 <= mean(objective_drops) <= .55 and gain_lower >= .15:
                objective_checks += 1
            rows.append(dict(family=family, regime=law, draws=seeds, witness_gain=mean(gains), gain_lower=gain_lower,
                             ceiling=task.ceiling, objective_drop=mean(objective_drops) if law == 'objective' else None,
                             objective_fixed_payoff=mean(fixed_values) if law == 'objective' else None,
                             minimum_witness_interactions=min(counts), maximum_witness_interactions=max(counts),
                             ordinary_control_risk=ordinary[0], ordinary_repair_risk=ordinary[1],
                             challenge_control_risk=challenged[0], challenge_repair_risk=challenged[1],
                             isolated_faults=verify_fault))
    if objective_checks < 2:
        raise ValueError('at least two new families require independent positive objective-change headroom')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the repair admission panel changed after registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    args = parser.parse_args()
    headroom(args.headroom)
