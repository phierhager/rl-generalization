"""Compose identified invertible effects by searching backwards from observed goals."""

from collections import deque

import numpy as np

from wide_transfer.latent_board import exact_permutation
from wide_transfer.spatial_search import StructuredSearch


MAX_PREDECESSORS = 8192


class InverseSearch(StructuredSearch):
    def __init__(self, source):
        super().__init__(source.models, source.shape, source.goals)
        self.inverses = {}
        for command, model in self.models.items():
            forward = exact_permutation(model)
            if forward is not None:
                self.inverses[command] = np.argsort(forward)
        self.predecessors = None
        self.queries, self.hits = 0, 0

    @property
    def eligible(self):
        return bool(self.inverses and self.goals.size)

    def backwards(self):
        routes = {np.asarray(goal, dtype=np.uint64).tobytes(): () for goal in self.goals}
        open_nodes = deque(routes)
        while open_nodes and len(routes) < MAX_PREDECESSORS:
            following = open_nodes.popleft()
            state = np.frombuffer(following, dtype=np.uint64)
            for command, inverse in self.inverses.items():
                earlier = state[inverse].tobytes()
                if earlier in routes:
                    continue
                routes[earlier] = (command, *routes[following])
                if len(routes) == MAX_PREDECESSORS:
                    break
                open_nodes.append(earlier)
        return routes

    def plan(self, initial, horizon):
        if self.eligible:
            if self.predecessors is None:
                self.predecessors = self.backwards()
            self.queries += 1
            route = self.predecessors.get(np.asarray(initial, dtype=np.uint64).tobytes())
            if route and len(route) < horizon:
                self.hits += 1
                return route
        return super().plan(initial, horizon)
