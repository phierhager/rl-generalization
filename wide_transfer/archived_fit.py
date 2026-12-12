"""Propose repairs from checked effects that survived earlier policy selection."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.latent_board import Belief, LatentController, conserved_labels, exact_permutation
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.spatial_fit import SpatialFit
from wide_transfer.spatial_search import view
from wide_transfer.stochastic_fit import StochasticFit
from wide_transfer.stochastic_renewal import recollect


ARCHIVE_PROBES = 2048


@dataclass(frozen=True)
class EffectEvidence:
    policy: SpatialController
    counts: Counter

    def checked_mask(self, trials):
        shape = self.policy.search.shape
        models = self.policy.search.models
        permutations = {action: move for action, model in models.items() if (move := exact_permutation(model)) is not None}
        masked, validated = 0, 0
        for trial in trials:
            initial = view(trial.observation)
            if initial is None or initial.shape != shape:
                continue
            if not (set(map(int, initial.ravel())) - self.counts.keys()):
                continue
            masked += 1
            belief = Belief.empty(self.counts).measure(initial.ravel())
            if belief is None:
                return False
            checked = False
            for _, action, result in trial.trace:
                observed = view(result.observation)
                if observed is None or observed.shape != shape or action not in models:
                    break
                if belief.known.all():
                    forecast, identified = models[action].predict(belief.labels)
                    if not identified:
                        break
                    belief = Belief(self.counts, forecast, belief.known)
                elif action in permutations:
                    belief = belief.shift(permutations[action])
                else:
                    break
                belief = belief.measure(observed.ravel())
                if belief is None:
                    return False
                checked = True
            validated += checked
        return masked >= 3 and validated >= 3

    def response_changed(self, trials):
        shape = self.policy.search.shape
        for trial in trials:
            observation = trial.observation
            for _, action, result in trial.trace:
                before, after = view(observation), view(result.observation)
                observation = result.observation
                if action not in self.policy.search.models or before is None or after is None or before.shape != shape or after.shape != shape:
                    continue
                state, identified = self.policy.search.models[action].predict(before.ravel())
                if identified and not np.array_equal(state, after.ravel()):
                    return True
        return False


class ArchivedFit(StochasticFit):
    def __init__(self, interface, seed, baseline, previous, archives):
        super().__init__(interface, seed, baseline, previous, require_fresh=True)
        self.seed, self.archives = seed, archives
        self.archived_candidate = None

    def calibrate(self, world, limit):
        self.archived_candidate = None
        if self.shape is None:
            return super().calibrate(world, limit)
        recent = self.trials[-32:]
        stored = self.archives.get(self.shape)
        if stored is not None:
            interface = world.interface
            if stored.checked_mask(recent):
                self.archived_candidate = LatentController(stored.policy.search, stored.counts, interface.horizon,
                                                           interface.fallback, interface.fixed_retreat, 4)
            elif stored.response_changed(recent):
                deadline = min(limit, world.spent + ARCHIVE_PROBES)
                proposal = recollect(world, DeadlineController(stored.policy), deadline, f"archived-actions:{self.seed}")
                if proposal is not None:
                    self.archived_candidate = proposal.base
        exact = SpatialFit.bank(self).get("spatial")
        if exact is not None:
            counts = conserved_labels(self.trials, self.shape)
            if counts is not None and (stored is None or stored.counts == counts):
                self.archives[self.shape] = EffectEvidence(exact, counts)
        super().calibrate(world, limit)

    def bank(self):
        choices = super().bank()
        if self.archived_candidate is not None:
            choices["archived_effects"] = self.archived_candidate
        return choices
