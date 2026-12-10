"""Recover logging propensities for an independently randomized policy per episode."""

import numpy as np


def command_propensities(actions, policy_actions, lengths, weights):
    """Reconstruct propensities on actual logged public histories.

    Each episode executes a deterministic policy drawn once at reset. The
    draw is independent of environment randomness conditional on the supplied
    reset information. Policy actions have shape (episodes, policies, steps)
    and predict each fixed policy on the same observed histories. Known
    assignment weights may be shared or supplied separately for each reset.
    The output is suitable for a signed paired trajectory certificate.
    """
    actions, policy_actions, lengths = (np.asarray(values) for values in (actions, policy_actions, lengths))
    weights = np.asarray(weights, dtype=float)
    if (actions.ndim != 2 or not actions.size or policy_actions.ndim != 3 or not policy_actions.shape[1]
            or (policy_actions.shape[0], policy_actions.shape[2]) != actions.shape
            or actions.dtype.kind not in "iu" or policy_actions.dtype.kind not in "iu"
            or lengths.shape != (len(actions),) or lengths.dtype.kind not in "iu"
            or not np.all((0 <= lengths) & (lengths <= actions.shape[1]))):
        raise ValueError("provide aligned fixed-policy command predictions and complete episode lengths")
    if weights.shape == (policy_actions.shape[1],):
        weights = np.broadcast_to(weights, policy_actions.shape[:2])
    if (weights.shape != policy_actions.shape[:2] or not np.all((0 <= weights) & (weights <= 1))
            or not np.allclose(weights.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError("provide the known normalized assignment weights for each episode")

    matching = weights
    surviving = matching.sum(axis=1)
    propensities = np.ones(actions.shape)
    for step in range(actions.shape[1]):
        relevant = step < lengths
        agrees = policy_actions[:, :, step] == actions[:, step, None]
        matching = np.where(agrees | ~relevant[:, None], matching, 0.)
        retained = matching.sum(axis=1)
        if np.any(retained <= 0):
            raise ValueError("the declared logging mixture gives an observed action path zero probability")
        propensities[:, step] = retained / surviving
        surviving = retained
    return propensities
