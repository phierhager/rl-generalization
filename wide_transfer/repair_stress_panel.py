"""Register protected reset pressure on three new mechanisms."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import stress_checkers as checkers
from wide_transfer import stress_slosh as slosh
from wide_transfer import stress_synchrony as synchrony
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.guarded_evaluation import ALIAS, QUALIFIED_LAWS
from wide_transfer.panel import FALLBACK, shifted
from wide_transfer.repair_stress_evaluation import Evaluation
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_repair_stress import verify


NAMESPACE = "external-protected-challenge"
DRAWS, ENGINEERING = range(1123200, 1124736), 1124999
FAMILIES = {"checkers": Family(checkers.HORIZON), "carriage_slosh": Family(slosh.HORIZON),
            "clock_synchrony": Family(synchrony.HORIZON), "synchrony_unprotected": Family(synchrony.HORIZON, qualified=False)}
SHARDS = dict(checkers=64, carriage_slosh=48, clock_synchrony=48, synchrony_unprotected=8)
MODULES = dict(checkers=checkers, carriage_slosh=slosh, clock_synchrony=synchrony, synchrony_unprotected=synchrony)
FACTORIES = dict(checkers=checkers.Checkers, carriage_slosh=slosh.Slosh, clock_synchrony=synchrony.Synchrony,
                 synchrony_unprotected=synchrony.Synchrony)
SOURCES = (
    ".github/workflows/wide-transfer-repair-stress-panel.yml",
    "WIDE_TRANSFER_REPAIR_STRESS_PANEL.md",
    "wide_transfer/repair-stress-headroom.csv",
    "wide_transfer/repair-stress-native-requirements.txt",
    "wide_transfer/repair_stress_panel.py",
    "wide_transfer/stress_checkers.py",
    "wide_transfer/stress_slosh.py",
    "wide_transfer/stress_synchrony.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "repair-stress-panel-lock.json"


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


def ceiling(_family, _law):
    return 1.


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
    tail = .05 / (8 * len(families))
    rows, qualified = [], 0
    for family in families:
        module, floor = MODULES[family], FAMILIES[family].baseline
        q, stress = module.ORDINARY_PRESSURE, module.CHALLENGE_PRESSURE
        if not .001 <= q <= .015 or stress < max(.12, 10 * q):
            raise ValueError(f"the reset strata lack the registered prevalence contrast for {family}")
        by_law = {law: [] for law in regimes(family)}
        common, pressured, safer, deltas = [], [], [], []
        for index in range(64):
            seed = f"repair-challenge-adapter:{family}:{index}"
            base = fixed_value(family, "dynamics", seed, module.reference, forced=False)
            baseline_tail = fixed_value(family, "dynamics", seed, module.reference, forced=True, challenged=True)
            usual = fixed_value(family, "dynamics", seed, module.fragile, forced=False)
            adverse = fixed_value(family, "dynamics", seed, module.fragile, forced=True, challenged=True)
            safe = fixed_value(family, "dynamics", seed, lambda fb: module.witness(fb, "dynamics"), forced=True, challenged=True)
            safe_usual = fixed_value(family, "dynamics", seed, lambda fb: module.witness(fb, "dynamics"), forced=False)
            if min(base, baseline_tail, safe, safe_usual) < floor:
                raise ValueError(f"the stress assay broke the reference or robust witness in {family}/{index}")
            common.append(usual)
            pressured.append(adverse)
            safer.append(safe - baseline_tail)
            deltas.append((1 - q) * (safe_usual - usual) + q * (safe - adverse))
            for law in by_law:
                b = fixed_value(family, law, seed, module.reference)
                w = fixed_value(family, law, seed, lambda fb: module.witness(fb, law))
                if min(w, b) < floor:
                    raise ValueError(f"the fixed protected witness exceeded the safe range in {family}/{law}/{index}")
                by_law[law].append(w - b)
            if fixed_value(family, ALIAS, seed, module.fragile) != fixed_value(family, ALIAS, seed, module.fragile, challenged=True):
                raise ValueError(f"the decoy reset changed the ordinary response on {family}/{index}")
        common_losses, pressured_losses = sum(v < floor for v in common), sum(v < floor for v in pressured)
        safer_lower = paired_lower(safer, tail)
        qualified += not common_losses and pressured_losses == 64 and abs(mean(deltas)) <= .05 and safer_lower > 0.
        for law, gains in by_law.items():
            rows.append(dict(family=family, regime=law, draws=len(gains), witness_gain=mean(gains),
                             witness_gain_lower=paired_lower(gains, tail), ordinary_tail_weight=q, challenge_tail_weight=stress,
                             nominal_stratum_losses=common_losses, pressured_stratum_losses=pressured_losses,
                             safer_challenge_gain_lower=safer_lower, robust_minus_fragile_gain=mean(deltas)))
    if qualified < 2 or any(row["witness_gain_lower"] <= 0 for row in rows):
        raise ValueError(f"the fixed challenge roster failed its prospective criteria: {rows}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the protected challenge environment registration has changed")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)
