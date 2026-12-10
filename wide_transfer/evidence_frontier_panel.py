"""Register unseen decision families under the sealed response-transport learner."""

from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import continual_evaluation
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.evidence_frontier_tasks import (
    HARVESTER_HORIZON,
    LINK_HORIZON,
    MATCHING_HORIZON,
    DelayedErasureLink,
    HarvesterWitness,
    LinkWitness,
    MatchingWitness,
    ReservationMatching,
    StickSlipHarvester,
)
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.transport_response_comparison import replay
from wide_transfer.transport_response_evaluation import TransportResponseEvaluation
from wide_transfer.transport_response_shard_recovery import repair_stage
from wide_transfer.verify import ROOT
from wide_transfer.verify_evidence_frontier import verify


NAMESPACE = "external-evidence-frontier"
FAMILIES = {
    "perishable_reservation_matching": Family(MATCHING_HORIZON),
    "stick_slip_harvester": Family(HARVESTER_HORIZON),
    "delayed_erasure_link": Family(LINK_HORIZON),
    "erasure_link_unprotected": Family(LINK_HORIZON, qualified=False),
}
SHARDS = {family: 64 if spec.qualified else 8 for family, spec in FAMILIES.items()}
FACTORIES = dict(zip(FAMILIES, (ReservationMatching, StickSlipHarvester, DelayedErasureLink, DelayedErasureLink),
                     strict=True))
WITNESSES = dict(zip((name for name, spec in FAMILIES.items() if spec.qualified),
                     (MatchingWitness, HarvesterWitness, LinkWitness), strict=True))
SOURCES = (
    ".github/workflows/wide-transfer-evidence-frontier-panel.yml",
    "WIDE_TRANSFER_EVIDENCE_FRONTIER_PANEL.md",
    "confirmatory/requirements-core.txt",
    "wide_transfer/evidence_frontier_panel.py",
    "wide_transfer/evidence_frontier_tasks.py",
    "wide_transfer/transport_response_report.py",
    "wide_transfer/transport_response_shard_recovery.py",
)
MANIFEST = ROOT / "wide_transfer" / "evidence-frontier-panel-lock.json"


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


def enforced_floor(family, _regime):
    spec = FAMILIES[family]
    return spec.baseline if spec.qualified else None


class NativeEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.task = FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError("a command overlaps the registered retreat action")
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=floor, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None


def feasible_values(family, regime, seed, count):
    native = NativeEpisodes(family, regime, 0, seed)
    try:
        checked = CheckedTrials(native)
        values = []
        for _ in range(count):
            checked.reset()
            policy = WITNESSES[family](native.task, regime)
            for _ in range(checked.interface.horizon - 1):
                _, outcome = checked.step(policy.action())
                if outcome.done:
                    break
            if not outcome.done or native.blocked:
                raise ValueError("a public witness left the registered action or horizon envelope")
            values.append(outcome.reward)
        return values
    finally:
        native.close()


def oracle_bracket(family, regime, seed):
    values = feasible_values(family, regime, seed, ASSESSMENT_RESETS)
    return mean(values), 1.


class FrozenExternalEvaluation(TransportResponseEvaluation):
    def case(self, family, regime, draw):
        # The adapter reads completed transport records for attribution after the frozen run.
        with patch.object(continual_evaluation, "stage", repair_stage):
            row = super().case(family, regime, draw)
        row["previous_response_comparison"] = replay(self, row)
        return row


PANEL = FrozenExternalEvaluation(NAMESPACE, FAMILIES, NativeEpisodes, regimes, oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={path: file_hash(ROOT / path) for path in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the external task registration source is missing or changed")
    return file_hash(MANIFEST)
