"""Store checked public marker feedback alongside raw observation memory."""

from itertools import combinations

import numpy as np

from wide_transfer.certified_success_memory import SuccessMemory, SuccessMemoryFit, restore as restore_memory
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.live_response_learner import LiveTranslation
from wide_transfer.spatial_search import view
from wide_transfer.success_reuse_development import demonstrations
from wide_transfer.tracked_feedback_development import MarkerFeedback, tested_labels
from wide_transfer.transport_learner import Translated


class MarkerMemory(MarkerFeedback, SuccessMemory):
    def record(self):
        return dict(super().record(), marker_feedback=dict(labels=list(self.markers), shape=self.shape))

    @classmethod
    def restore(cls, record):
        instance = super().restore(record)
        data = record["marker_feedback"]
        instance.markers = tuple(data["labels"])
        instance.motion = False
        instance.shape = tuple(data["shape"])
        instance.scale_position = np.maximum(np.asarray(instance.shape) - 1, 1)
        instance.pairs = tuple(combinations(range(len(instance.markers)), 2))
        return instance


def restore(record, horizon):
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        translation = LiveTranslation if record.get("live_guard_transport") else Translated
        return translation(restore(record["transport"], horizon), dict(record["mapping"]))
    if "marker_feedback" in record:
        return MarkerMemory.restore(record)
    return restore_memory(record, horizon)


def feedback_kind(record):
    while record:
        if "marker_feedback" in record:
            return "markers"
        if "success_memory" in record:
            return "raw"
        record = record.get("deadline") or record.get("transport")
    return None


class MarkerMemoryFit(SuccessMemoryFit):
    def __init__(self, interface, seed, baseline, previous, archives):
        super().__init__(interface, seed, baseline, previous, archives)
        self.marker_source, self.marker_feedback = None, None

    def bank(self):
        choices = super().bank()
        if self.marker_source != len(self.trials):
            self.marker_source = len(self.trials)
            interface = self.state.interface
            self.marker_feedback = None
            if self.memory is not None and view(self.trials[0].observation) is not None:
                _, samples, _ = demonstrations(self.trials, interface.fixed_retreat, interface.fallback, self.seed)
                labels = tested_labels(samples)
                if labels:
                    self.marker_feedback = MarkerMemory(samples, interface.fallback, labels, motion=False)
        if self.marker_feedback is not None:
            choices["marker_feedback"] = self.marker_feedback
        return choices
