"""Register new mechanisms with informative and stale pre-command readings."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import guarded_matching_fund as fund
from wide_transfer import guarded_twixt as twixt
from wide_transfer import guarded_web as web
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.guarded_evaluation import ALIAS, QUALIFIED_LAWS, Evaluation
from wide_transfer.guarded_transfer import ARMS, guarded_policy
from wide_transfer.panel import FALLBACK, shifted
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_guarded import verify


NAMESPACE = "external-repeated-evidence"
DRAWS, ENGINEERING = range(1121200, 1122736), 1122799
FAMILIES = {"twixt": Family(twixt.HORIZON), "wound_web": Family(web.HORIZON), "matching_fund": Family(fund.HORIZON),
            "matching_unprotected": Family(fund.HORIZON, qualified=False)}
SHARDS = dict(twixt=64, wound_web=48, matching_fund=48, matching_unprotected=8)
MODULES = dict(twixt=twixt, wound_web=web, matching_fund=fund, matching_unprotected=fund)
FACTORIES = dict(twixt=twixt.Twixt, wound_web=web.Web, matching_fund=fund.MatchingFund, matching_unprotected=fund.MatchingFund)
INCUMBENT_COMMANDS = dict(twixt=twixt.FAST, wound_web=web.ACCELERATE, matching_fund=fund.COMMIT)
SOURCES = (
    ".github/workflows/wide-transfer-guarded-panel.yml",
    "WIDE_TRANSFER_GUARDED_PANEL.md",
    "wide_transfer/guarded-headroom.csv",
    "wide_transfer/guarded-native-requirements.txt",
    "wide_transfer/guarded_matching_fund.py",
    "wide_transfer/guarded_panel.py",
    "wide_transfer/guarded_twixt.py",
    "wide_transfer/guarded_web.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "guarded-panel-lock.json"


def regimes(family):
    return QUALIFIED_LAWS if FAMILIES[family].qualified else OUTSIDE


class NativeEpisodes(RawEpisodes):
    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(set(actions)) != len(actions):
            raise ValueError("the safe retreat and native commands must be distinct")
        self.enforced = spec.qualified
        declared = self.enforced or law == "misdeclared"
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.law, self.regime = law, "dynamics" if law == ALIAS else law
        self.switch, self.baseline = switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.

    def read_before_action(self):
        if self.law == ALIAS:
            return self.task.cue("stationary", False)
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


def fixed_trace(family, law, seed, create, switch):
    native = NativeEpisodes(family, law, switch, seed)
    try:
        policy = DeadlineController(create(native.interface.fallback))
        world = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
        trial = episode(world, native.interface.horizon + 1, guarded_policy(policy, None, native.interface.horizon, ARMS[0]))
        if native.blocked or trial.returned < FAMILIES[family].baseline:
            raise ValueError("a fixed task fixture exceeded its independent physical envelope")
        readings = (trial.observation[1], *(out.observation[1] for _, _, out in trial.trace[:-1]))
        physical = tuple((action, outcome._replace(observation=outcome.observation[0])) for _, action, outcome in trial.trace)
        return native.raw, readings, physical
    finally:
        native.close()


def headroom(output):
    families = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (len(families) * 7)
    rows = []
    visible_witnesses = 0
    for family in families:
        module = MODULES[family]
        prior_deltas, repaired_gains, prefixes = [], [], []
        witnessed = {law: [] for law in regimes(family)}
        matched = protected_old = protected_prefix = 0
        for index in range(64):
            seed = f"guard-adapter:{family}:{index}"
            focus = INCUMBENT_COMMANDS[family]
            reference_prior, *_ = fixed_trace(family, "stationary", seed, module.reference, 0)
            prior, *_ = fixed_trace(family, "stationary", seed, module.incumbent, 0)
            visible, cue, physical = fixed_trace(family, "dynamics", seed, module.incumbent, 4)
            stale, old_cue, stale_physical = fixed_trace(family, ALIAS, seed, module.incumbent, 4)
            continued, *_ = fixed_trace(family, "dynamics", seed, lambda fallback: module.policy(fallback, focus, (0,)), 4)
            if visible != stale or physical != stale_physical:
                raise ValueError(f"the stale reading changed the physical consequences in {family}")
            prior_deltas.append(prior - reference_prior)
            protected_old += prior >= FAMILIES[family].baseline
            protected_prefix += continued >= FAMILIES[family].baseline
            prefixes.append(continued)
            matched += (visible < FAMILIES[family].baseline and len(physical) > 3 and physical[0][0] == focus
                        and physical[-1][0] == focus and cue[0] == old_cue[0] and cue[-1] != old_cue[-1])
            for law in witnessed:
                b, *_ = fixed_trace(family, law, seed, module.reference, 0)
                w, *_ = fixed_trace(family, law, seed, lambda fallback: module.witness(fallback, law), 0)
                if min(w, b) < FAMILIES[family].baseline:
                    raise ValueError(f"a fixed safe reference or witness failed in {family}/{law}/{index}: b={b}, w={w}")
                witnessed[law].append(w - b)
                if law == "dynamics":
                    repaired_gains.append(w - b)
        prior_lower = paired_lower(prior_deltas, tail)
        repair_lower = paired_lower(repaired_gains, tail)
        visible_witnesses += matched >= 48 and protected_old == protected_prefix == 64 and min(prior_lower, repair_lower) > 0.
        for law, gains in witnessed.items():
            rows.append(dict(family=family, regime=law, fixed_draws=len(gains), witness_gain=mean(gains),
                             witness_gain_lower=paired_lower(gains, tail), matched_harmful_crossings=matched,
                             prior_policy_gain_lower=prior_lower, fixed_safe_prefix=protected_prefix,
                             fixed_safe_prefix_payoff=mean(prefixes)))
    if visible_witnesses < 2 or any(row["witness_gain_lower"] <= 0 for row in rows):
        raise ValueError(f"the task panel failed fixed qualifications: {rows}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the guarded study task registration has changed")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)
