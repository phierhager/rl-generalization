"""Persist a shared return predictor that passes held-command and episode checks."""

import numpy as np

from wide_transfer.certified_available_feedback import PROPOSAL, AvailableMemory, AvailableMemoryFit, restore as restore_memory
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.held_command_value_development import RankedAvailability, SharedReturn
from wide_transfer.live_partial_repair_development import RecordedTranslation
from wide_transfer.live_response_learner import LiveTranslation
from wide_transfer.transport_learner import Translated


class PersistedScores(SharedReturn):
    def record(self):
        models = [{"center": center.tolist(), "scale": scale.tolist(), "coefficients": coefficient.tolist()}
                  for center, scale, coefficient in self.models]
        return dict(field_start=self.block.start, field_stop=self.block.stop, columns=self.columns.tolist(),
                    identified=self.identified.tolist(), models=models)

    @classmethod
    def from_record(cls, record, base, horizon):
        instance = cls.__new__(cls)
        instance.base, instance.horizon = base, horizon
        instance.size = len(base.actions)
        instance.block = slice(record["field_start"], record["field_stop"])
        instance.columns = np.asarray(record["columns"], dtype=int)
        instance.identified = np.asarray(record["identified"], dtype=int)
        instance.models = [tuple(np.asarray(model[key], dtype=float) for key in ("center", "scale", "coefficients"))
                           for model in record["models"]]
        instance.lifts = []
        return instance


class CheckedCommandValue(RankedAvailability):
    def record(self):
        return dict(super().record(), checked_command_value=self.scoring.record())


def restore(record, horizon):
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        if record.get("identified_transport"):
            translation = RecordedTranslation
        else:
            translation = LiveTranslation if record.get("live_guard_transport") else Translated
        return translation(restore(record["transport"], horizon), dict(record["mapping"]))
    if "checked_command_value" in record:
        base = AvailableMemory.from_record(record, horizon)
        return CheckedCommandValue(base, PersistedScores.from_record(record["checked_command_value"], base, horizon))
    return restore_memory(record, horizon)


class CheckedCommandFit(AvailableMemoryFit):
    def __init__(self, interface, seed, baseline, previous, archives):
        super().__init__(interface, seed, baseline, previous, archives)
        self.score_snapshot = -1
        self.scores = None

    def bank(self):
        bank = super().bank()
        if PROPOSAL not in bank:
            return bank
        base = bank[PROPOSAL]
        if self.score_snapshot != len(self.trials):
            self.scores = PersistedScores(base, self.state.interface.horizon, self.trials, self.seed, shuffle=False)
            self.score_snapshot = len(self.trials)
        if len(self.scores.models) == 2:
            bank[PROPOSAL] = CheckedCommandValue(base, self.scores)
        return bank
