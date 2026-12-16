"""Search through categorical successors identified by the fitted action hypotheses."""

import numpy as np

from wide_transfer.spatial_goal import SpatialToken


DEPTH, BEAM = 7, 64


def view(observation):
    return observation.view[0] if isinstance(observation, SpatialToken) else None


def impurity(views):
    rows = (views[..., :, None] == views[..., None, :]).sum(axis=-1).max(axis=-1)
    return (views.shape[-1] - rows).sum(axis=-1)


class StructuredSearch:
    def __init__(self, models, shape, goals):
        self.models, self.shape = models, shape
        self.goals = np.asarray(goals)

    def rank(self, boards):
        if self.goals.size:
            return (boards[:, None, :] != self.goals[None, :, :]).sum(axis=-1).min(axis=1)
        images = boards.reshape(-1, *self.shape)
        return np.minimum(impurity(images), impurity(np.swapaxes(images, 1, 2)))

    def plan(self, initial, horizon):
        initial = initial.ravel()
        best, route = int(self.rank(initial[None, :])[0]), ()
        starting_key = initial.tobytes()
        visited = {starting_key}
        states, paths = initial[None, :], [()]
        for _ in range(min(DEPTH, horizon - 1)):
            successors, commands = [], []
            for action, model in self.models.items():
                next_boards, valid = model.predict(states)
                for predicted, path, accepted in zip(next_boards, paths, valid, strict=True):
                    key = predicted.tobytes()
                    if accepted and key == starting_key and best == 0:
                        return (*path, action)
                    if accepted and key not in visited:
                        visited.add(key)
                        successors.append(predicted)
                        commands.append((*path, action))
            if not successors:
                break
            matrix = np.asarray(successors)
            scores = self.rank(matrix)
            keep = np.argsort(scores, kind="stable")[:BEAM]
            if scores[keep[0]] < best:
                best, route = int(scores[keep[0]]), commands[keep[0]]
                if best == 0:
                    break
            states, paths = matrix[keep], [commands[index] for index in keep]
        return route
