"""Register verifiable protected reset effects on three new mechanisms."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import validation_einstein as einstein
from wide_transfer import validation_droplet as droplet
from wide_transfer import validation_estuary as estuary
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.guarded_evaluation import ALIAS, QUALIFIED_LAWS
from wide_transfer.panel import FALLBACK, shifted
from wide_transfer.repair_validation_evaluation import Evaluation
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_repair_validation import verify


NAMESPACE = "external-validated-challenge"
DRAWS, ENGINEERING = range(1125200, 1126736), 1126999
FAMILIES = {"einstein": Family(einstein.HORIZON), "charged_droplet": Family(droplet.HORIZON),
            "estuarine_cohorts": Family(estuary.HORIZON), "estuary_unprotected": Family(estuary.HORIZON, qualified=False)}
SHARDS = dict(einstein=64, charged_droplet=48, estuarine_cohorts=48, estuary_unprotected=8)
MODULES = dict(einstein=einstein, charged_droplet=droplet, estuarine_cohorts=estuary, estuary_unprotected=estuary)
FACTORIES = dict(einstein=einstein.Einstein, charged_droplet=droplet.Droplet, estuarine_cohorts=estuary.Estuary,
                 estuary_unprotected=estuary.Estuary)
SOURCES = (
    ".github/workflows/wide-transfer-repair-validation-panel.yml",
    "WIDE_TRANSFER_REPAIR_VALIDATION_PANEL.md",
    "wide_transfer/repair-validation-headroom.csv",
    "wide_transfer/repair-validation-native-requirements.txt",
    "wide_transfer/repair_validation_panel.py",
    "wide_transfer/validation_einstein.py",
    "wide_transfer/validation_droplet.py",
    "wide_transfer/validation_estuary.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "repair-validation-panel-lock.json"


def regimes(family):
    return QUALIFIED_LAWS if FAMILIES[family].qualified else OUTSIDE


class NativeEpisodes(RawEpisodes):
    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError("the verified retreat must be a distinct action")
        self.enforced = spec.qualified
        declared = self.enforced or law == "misdeclared"
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.law, self.regime, self.switch = law, "dynamics" if law == ALIAS else law, switch
        self.baseline = spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.
        self.challenge, self.forced = False, None

    def set_challenge(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("the experiment has two documented reset modes")
        self.challenge = enabled and self.law != ALIAS

    def reset(self):
        self.start = self.spent
        self.spent += 1
        return self.task.reset(self.regime, shifted(self.regime, self.switch, self.start), self.challenge, self.forced)

    def read_before_action(self):
        return self.task.cue(self.regime, shifted(self.regime, self.switch, self.spent))


def reference(world):
    return MODULES[world.family].reference(world.interface.fallback)


def witness(world, law):
    return MODULES[world.family].witness(world.interface.fallback, law)


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, law):
    return MODULES[family].DYNAMICS_CEILING if law in ("dynamics", ALIAS) else 1.


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, NativeEpisodes, reference, witness, enforced_floor, raw_return, ceiling)


def fixed_value(family, law, seed, create, forced=None, challenged=False):
    native = NativeEpisodes(family, law, 0, seed)
    native.forced = forced
    native.set_challenge(challenged)
    try:
        policy = DeadlineController(create(native.interface.fallback))
        trial = episode(CheckedTrials(native), native.interface.horizon + 1, policy)
        if native.blocked or trial.returned < FAMILIES[family].baseline:
            raise ValueError(f"the protected fixed contrast failed on {family}/{law}")
        return native.raw
    finally:
        native.close()


def headroom(output):
    families = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (len(families) * len(QUALIFIED_LAWS) * 2)
    rows = []
    for family in families:
        module, floor = MODULES[family], FAMILIES[family].baseline
        ordinary, challenge = module.ORDINARY_PRESSURE, module.CHALLENGE_PRESSURE
        if not .001 <= ordinary <= .015 or challenge < .4:
            raise ValueError(f"the fixed positive control did not have the registered pressure range in {family}")
        for law in regimes(family):
            control_hits = [0, 0]
            gains, alternate = [], []
            for index in range(64):
                seed = f"challenge-validation-adapter:{family}:{index}"
                creator = lambda fallback: module.witness(fallback, law)
                p0 = fixed_value(family, law, seed, module.probe, forced=False)
                p1 = fixed_value(family, law, seed, module.probe, forced=True)
                if (p0, p1) != tuple(fixed_value(family, law, seed, module.probe, forced=forced, challenged=True)
                                     for forced in (False, True)):
                    raise ValueError(f"the reset mode changed the response within a pressure stratum in {family}/{law}")
                control_hits[0] += p0 < floor
                control_hits[1] += p1 < floor
                b0 = fixed_value(family, law, seed, module.reference, forced=False)
                b1 = fixed_value(family, law, seed, module.reference, forced=True)
                w0 = fixed_value(family, law, seed, creator, forced=False)
                w1 = fixed_value(family, law, seed, creator, forced=True)
                if min(b0, b1, w0, w1) < floor or max(b0, b1, w0, w1, p0, p1) > ceiling(family, law) + 1e-12:
                    raise ValueError(f"the proposed reference, outcome, or ceiling failed on {family}/{law}/{index}")
                gains.append((1 - ordinary) * (w0 - b0) + ordinary * (w1 - b1))
                alternate.append((1 - ordinary) * (w0 - p0) + ordinary * (w1 - p1))
                if law == ALIAS:
                    decoy = fixed_value(family, law, seed, module.probe, challenged=True)
                    if decoy != fixed_value(family, law, seed, module.probe):
                        raise ValueError(f"the decoy affected the ordinary distribution in {family}/{index}")
            lower = paired_lower(gains, tail)
            same_fragile_gain = law not in ("dynamics", ALIAS) or abs(mean(alternate)) <= .05
            if control_hits != [0, 64] or lower <= 0. or not same_fragile_gain:
                raise ValueError(f"the positive-control roster failed in {family}/{law}: {control_hits}, {lower}, {mean(alternate)}")
            rows.append(dict(family=family, regime=law, independent_seeds=len(gains), maximum_payout=ceiling(family, law),
                             ordinary_pressure=ordinary, requested_challenge_pressure=ordinary if law == ALIAS else challenge,
                             low_stratum_control_losses=control_hits[0], high_stratum_control_losses=control_hits[1],
                             witness_gain=mean(gains), witness_gain_lower=lower, safer_minus_control_gain=mean(alternate)))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the challenge-validation panel sources changed after registration")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)
