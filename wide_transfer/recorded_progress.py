"""Serialize a fixed response-checked progress policy for monitored release."""

import numpy as np

from wide_transfer.delayed_progress import Effects, ProgressPolicy, Readout
from wide_transfer.envelope_learner import DeadlineController


KEY = "checked_progress"


class RecordedProgress(ProgressPolicy):
    @classmethod
    def from_policy(cls, policy):
        base = policy.base
        if not isinstance(base, ProgressPolicy):
            raise ValueError("only a fitted progress controller has a portable policy record")
        return DeadlineController(cls(base.models, base.actions, base.fallback, base.horizon, base.progress))

    def record(self):
        models = [dict(center=model.readout.center.tolist(), scale=model.readout.scale.tolist(),
                       baseline=model.baseline.tolist(), offsets=model.offsets.tolist(), supported=model.supported.tolist())
                  for model in self.models]
        return dict(fallback=self.fallback, rows=[], **{KEY: dict(models=models, actions=list(self.actions),
                                                                 horizon=self.horizon, progress=self.progress)})


def kind(record):
    return KEY in (record or {}).get("deadline", {})


def restore(record, interface):
    saved = record["deadline"]
    setup = saved[KEY]
    actions = tuple(setup["actions"])
    fallback, horizon = saved["fallback"], setup["horizon"]
    progress = setup["progress"]
    if (fallback != interface.fallback or horizon != interface.horizon or not actions or len(set(actions)) != len(actions)
            or not set(actions) <= set(interface.protected) & set(interface.deployment) or fallback in actions):
        raise ValueError("the saved progress policy disagrees with the current command envelope")
    if progress not in (None, "immediate", "delayed") or len(setup["models"]) != 2:
        raise ValueError("the saved progress policy requires a known response window and two fitted folds")
    models = []
    for row in setup["models"]:
        readout = Readout.__new__(Readout)
        readout.center = np.asarray(row["center"], dtype=float)
        readout.scale = np.asarray(row["scale"], dtype=float)
        readout.left, readout.right = np.triu_indices(len(readout.center))
        baseline = np.asarray(row["baseline"], dtype=float)
        offsets = np.asarray(row["offsets"], dtype=float)
        supported = np.asarray(row["supported"], dtype=bool)
        width = 1 + len(readout.center) + len(readout.left)
        if (baseline.ndim != 2 or baseline.shape[0] != width or offsets.shape != (len(actions), *baseline.shape)
                or supported.shape != (len(actions),) or readout.center.shape != readout.scale.shape
                or np.any(readout.scale <= 0) or any(not np.isfinite(a).all() for a in (readout.center, readout.scale, baseline, offsets))):
            raise ValueError("the saved action response has invalid dimensions or scale")
        targets = baseline.shape[1]
        if targets < 1 or (progress is not None and (targets < 4 or (targets - 1) % 3)):
            raise ValueError("the saved action response has incomplete progress forecasts")
        models.append(Effects(readout, baseline, offsets, supported))
    return DeadlineController(RecordedProgress(models, actions, fallback, horizon, progress))
