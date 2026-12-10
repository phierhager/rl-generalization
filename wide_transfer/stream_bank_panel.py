"""Register independently measured weak comparative reversals with a better alternative."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import stream_bank_buoyancy as buoyancy
from wide_transfer import stream_bank_tiles as tiles
from wide_transfer import stream_bank_fusion as fusion
from wide_transfer.stream_bank_evaluation import Evaluation
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS
from wide_transfer.verify import ROOT
from wide_transfer.verify_stream_bank import verify


NAMESPACE = "external-stream-bank"
DRAWS, ENGINEERING = range(1120200, 1120968), 1120999
FAMILIES = {
    "tile_merging": Family(tiles.HORIZON),
    "buoyancy_control": Family(buoyancy.HORIZON),
    "active_sensor_fusion": Family(fusion.HORIZON),
    "fusion_unprotected": Family(fusion.HORIZON, qualified=False),
}
SHARDS = dict(tile_merging=32, buoyancy_control=24, active_sensor_fusion=24, fusion_unprotected=8)
MODULES = dict(tile_merging=tiles, buoyancy_control=buoyancy, active_sensor_fusion=fusion, fusion_unprotected=fusion)
FACTORIES = dict(tile_merging=tiles.Tiles, buoyancy_control=buoyancy.Buoyancy, active_sensor_fusion=fusion.Fusion,
                 fusion_unprotected=fusion.Fusion)
SOURCES = (
    ".github/workflows/wide-transfer-stream-bank-panel.yml",
    "WIDE_TRANSFER_STREAM_BANK_PANEL.md",
    "wide_transfer/stream-bank-headroom.csv",
    "wide_transfer/stream-bank-native-requirements.txt",
    "wide_transfer/stream_bank_buoyancy.py",
    "wide_transfer/stream_bank_tiles.py",
    "wide_transfer/stream_bank_panel.py",
    "wide_transfer/stream_bank_fusion.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "stream-bank-panel-lock.json"


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class NativeEpisodes(RawEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(set(actions)) != len(actions):
            raise ValueError("the verified retreat must have a distinct command")
        self.enforced = spec.qualified
        declared = self.enforced or regime == "misdeclared"
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.


def reference(world):
    return MODULES[world.family].reference(world.interface.fallback)


def witness(world, law):
    return MODULES[world.family].witness(world.interface.fallback, law)


def enforced_floor(family, _regime):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, NativeEpisodes, reference, witness, enforced_floor, raw_return)


def fixed_assessment(family, law, seed, create):
    native = NativeEpisodes(family, law, 0, f"assessment:{seed}")
    try:
        world, cap = CheckedTrials(native), native.interface.horizon + 1
        policy = DeadlineController(create(native.interface.fallback))
        outcomes = []
        for _ in range(ASSESSMENT_RESETS):
            trial = episode(world, world.spent + cap, policy)
            outcomes.append(raw_return(native, trial))
        if native.blocked or min(outcomes) < FAMILIES[family].baseline:
            raise ValueError("the independently assessed reference or proposed witness violated the raw floor")
        return mean(outcomes)
    finally:
        native.close()


def headroom(output):
    rows = []
    families = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (3 * len(families))
    for family in families:
        module = MODULES[family]
        original, edited = [], []
        regressions, headroom_values, ranking = [], [], []
        for index in range(64):
            seed = f"adapter-bank-headroom:{family}:{index}"
            before, after = (fixed_assessment(family, law, seed, module.incumbent) for law in ("stationary", "objective"))
            alternative = fixed_assessment(family, "stationary", seed, lambda fallback: module.witness(fallback, "objective"))
            current = PANEL.assess(family, "objective", seed)
            feasible = PANEL.assess(family, "objective", seed, is_witness=True)
            if min(current["minimum"], feasible["minimum"]) < FAMILIES[family].baseline:
                raise ValueError("the edited reference and public witness require a verified raw floor")
            original.append(before)
            edited.append(after)
            ranking.append(before - alternative)
            regressions.append(current["value"] - after)
            headroom_values.append(feasible["value"] - current["value"])
        rows.append(dict(family=family, batches=len(original), fixed_incumbent_before=mean(original),
                         fixed_incumbent_after=mean(edited), minimum_absolute_change=min(b - a for a, b in zip(original, edited, strict=True)),
                         prior_incumbent_advantage=mean(ranking), prior_advantage_lower=paired_lower(ranking, tail),
                         edited_reference_advantage=mean(regressions), minimum_reversal=min(regressions), maximum_reversal=max(regressions),
                         edited_advantage_lower=paired_lower(regressions, tail),
                         new_policy_headroom=mean(headroom_values), headroom_lower=paired_lower(headroom_values, tail)))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    if (any(row["headroom_lower"] <= 0 for row in rows)
            or sum(row["prior_advantage_lower"] > 0 and row["minimum_absolute_change"] >= 0
                   and .04 <= row["minimum_reversal"] <= row["maximum_reversal"] <= .09 for row in rows) < 2):
        raise ValueError("the selected tasks lack the registered headroom or weak comparative reversals")


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the stream bank registry differs from the prospective source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)
