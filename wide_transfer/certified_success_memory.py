"""Persist feedback policies fitted directly to protected successes."""

from base64 import b64decode, b64encode
from zlib import compress, decompress

import numpy as np
from scipy.spatial import cKDTree

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_distillation_development import NearestFeedback
from wide_transfer.live_response_learner import LiveTranslation
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.replanning_fit import ReplanningFit, restore as restore_replanning
from wide_transfer.spatial_search import view
from wide_transfer.success_reuse_development import demonstrations
from wide_transfer.transport_learner import Translated


class SuccessMemory(NearestFeedback):
    def record(self):
        vectors = np.asarray(self.tree.data, dtype="<f8", order="C")
        payload = dict(shape=vectors.shape, encoded=b64encode(compress(vectors.tobytes())).decode("ascii"),
                       scale=self.scale.tolist(), labels=self.labels.tolist(), episodes=list(self.episodes),
                       levels=self.levels.tolist() if self.categorical else None, history=self.history)
        return dict(success_memory=payload, fallback=self.fallback, rows=[])

    @classmethod
    def restore(cls, record):
        payload = record["success_memory"]
        instance = cls.__new__(cls)
        instance.fallback = record["fallback"]
        instance.history = payload["history"]
        instance.categorical = payload["levels"] is not None
        instance.levels = np.asarray(payload["levels"], dtype=np.uint64) if instance.categorical else None
        instance.labels = np.asarray(payload["labels"], dtype=int)
        instance.episodes = tuple(payload["episodes"])
        vectors = np.frombuffer(decompress(b64decode(payload["encoded"])), dtype="<f8").reshape(payload["shape"])
        instance.tree = cKDTree(vectors)
        instance.scale = np.asarray(payload["scale"], dtype=float)
        instance.guards, instance.table = {}, {}
        return instance


def restore(record, horizon):
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        translation = LiveTranslation if record.get("live_guard_transport") else Translated
        return translation(restore(record["transport"], horizon), dict(record["mapping"]))
    if "success_memory" in record:
        return SuccessMemory.restore(record)
    return restore_replanning(record, horizon)


class SuccessMemoryFit(ReplanningFit):
    def __init__(self, interface, seed, baseline, previous, archives):
        super().__init__(interface, seed, baseline, previous, archives)
        self.memory_source, self.memory = None, None

    def bank(self):
        choices = super().bank()
        if len(self.trials) != self.memory_source:
            self.memory_source = len(self.trials)
            interface = self.state.interface
            _, data, _ = demonstrations(self.trials, interface.fixed_retreat, interface.fallback, self.seed)
            identified = data and (isinstance(data[0][0], PublicVector) or view(data[0][0]) is not None)
            self.memory = SuccessMemory(data, interface.fallback, history=True) if identified else None
        if self.memory is not None:
            choices["success_memory"] = self.memory
        return choices
