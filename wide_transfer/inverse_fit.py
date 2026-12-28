"""Offer independently audited inverse plans alongside the frozen proposal bank."""

from wide_transfer.archived_fit import ArchivedFit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.inverse_spatial_search import InverseSearch
from wide_transfer.latent_board import LatentController, restore as restore_archive
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.transport_learner import Translated


class InverseSpatial(SpatialController):
    def record(self):
        return dict(super().record(), inverse_search=True)


class InverseLatent(LatentController):
    def record(self):
        return dict(super().record(), inverse_search=True)


def invert(policy):
    if type(policy) not in (LatentController, SpatialController):
        return None
    search = InverseSearch(policy.search)
    if not search.eligible:
        return None
    if isinstance(policy, LatentController):
        return InverseLatent(search, policy.counts, policy.horizon, policy.fallback, policy.floor, policy.probes)
    return InverseSpatial(search, policy.horizon, policy.fallback, policy.floor, policy.check_goal)


def uses_inverse(record):
    while record:
        if record.get("inverse_search"):
            return True
        record = record.get("deadline") or record.get("transport")
    return False


def restore(record, horizon):
    if not uses_inverse(record):
        return restore_archive(record, horizon)
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        return Translated(restore(record["transport"], horizon), dict(record["mapping"]))
    policy = invert(restore_archive(record, horizon))
    if policy is None:
        raise ValueError("inverse-search record has no identified predecessor model")
    return policy


class InverseFit(ArchivedFit):
    def __init__(self, interface, seed, baseline, previous, archives):
        super().__init__(interface, seed, baseline, previous, archives)
        self.inverse_candidates = {}

    def bank(self):
        choices = super().bank()
        for source, name in (("spatial", "inverse_spatial"), ("archived_effects", "inverse_archived")):
            plan = choices.get(source)
            previous, inverse = self.inverse_candidates.get(source, (None, None))
            if plan is not previous:
                inverse = invert(plan)
                self.inverse_candidates[source] = plan, inverse
            if inverse is not None:
                choices[name] = inverse
        return choices
