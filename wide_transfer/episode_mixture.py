"""Recover logging propensities for an independently randomized policy per episode."""

import numpy as np

from wide_transfer.stochastic_effects import lower_event


def _commands(actions, policy_actions, lengths):
    actions, policy_actions, lengths = (np.asarray(values) for values in (actions, policy_actions, lengths))
    if (actions.ndim != 2 or not actions.size or policy_actions.ndim != 3 or not policy_actions.shape[1]
            or (policy_actions.shape[0], policy_actions.shape[2]) != actions.shape
            or actions.dtype.kind not in "iu" or policy_actions.dtype.kind not in "iu"
            or lengths.shape != (len(actions),) or lengths.dtype.kind not in "iu"
            or not np.all((0 <= lengths) & (lengths <= actions.shape[1]))):
        raise ValueError("provide aligned fixed-policy command predictions and complete episode lengths")
    return actions, policy_actions, lengths


def command_propensities(actions, policy_actions, lengths, weights):
    """Reconstruct propensities on actual logged public histories.

    Each episode executes a deterministic policy drawn once at reset. The
    draw is independent of environment randomness conditional on the supplied
    reset information. Policy actions have shape (episodes, policies, steps)
    and predict each fixed policy on the same observed histories. Known
    assignment weights may be shared or supplied separately for each reset.
    The output is suitable for a signed paired trajectory certificate.
    """
    actions, policy_actions, lengths = _commands(actions, policy_actions, lengths)
    weights = np.asarray(weights, dtype=float)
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


def _calibrated_factors(compatible, retained, alpha, hidden_odds_limit):
    policies = retained.shape[-1]
    groups, labels = np.unique(retained.reshape(-1, policies), axis=0, return_inverse=True)
    labels = labels.reshape(retained.shape[:2])
    full_registry = len(groups)
    tail = alpha / len(groups)
    upper = np.ones(len(groups) + 1)
    for index, group in enumerate(groups):
        if np.all(group):
            continue
        only_outside = ~compatible[:, group].any(axis=1)
        upper[index] = 1. - lower_event(int(only_outside.sum()), len(compatible), tail)

    if hidden_odds_limit > 1.:
        upper = hidden_odds_limit * upper / (1. + (hidden_odds_limit - 1.) * upper)
    previous = np.column_stack((np.full(len(retained), full_registry), labels[:, :-1]))
    return upper[labels] / upper[previous]


def calibrated_path_factors(calibration, evaluation, *, alpha, contexts=None, hidden_odds_limit=1.):
    """Bound logging prefix probabilities when reset weights are missing.

    Each input is (actions, replayed policy actions, complete lengths). The
    registry has the same order and known deterministic policies. Unknown
    weights are shared across both logs, either globally or separately within
    the fixed reset categories in ``contexts=(calibration_ids, evaluation_ids)``.
    Conditional on latent reset conditions and the observed category, the
    assignment odds for every surviving group may be at most
    ``hidden_odds_limit`` times the category's marginal odds. A limit of one
    corresponds to independent assignment. Calibration resets are independent
    of the evaluation log. With error allowance alpha, each prefix product
    upper bounds its logging probability. Individual factors are ratios of
    bounds on nested groups. A category with no calibration gives upper one.
    """
    cal_actions, cal_replay, cal_lengths = _commands(*calibration)
    actions, replay, lengths = _commands(*evaluation)
    policies = cal_replay.shape[1]
    if replay.shape[1] != policies or not 0 < alpha < 1 or not 1. <= hidden_odds_limit < np.inf:
        raise ValueError("provide a shared logging registry, an error allowance, and a finite hidden assignment odds limit")

    cal_active = np.arange(cal_actions.shape[1]) < cal_lengths[:, None]
    compatible = np.all((cal_replay == cal_actions[:, None, :]) | ~cal_active[:, None, :], axis=2)
    active = np.arange(actions.shape[1]) < lengths[:, None]
    matches = (replay == actions[:, None, :]) | ~active[:, None, :]
    retained = np.logical_and.accumulate(matches, axis=2).transpose(0, 2, 1)
    if not np.all(compatible.any(axis=1)) or not np.all(retained[:, -1].any(axis=1)):
        raise ValueError("an observed trajectory has no compatible policy in the logging registry")

    if contexts is None:
        return _calibrated_factors(compatible, retained, alpha, hidden_odds_limit)

    calibration_ids, evaluation_ids = map(np.asarray, contexts)
    if (calibration_ids.shape != (len(cal_actions),) or evaluation_ids.shape != (len(actions),)
            or calibration_ids.dtype.kind not in "iu" or evaluation_ids.dtype.kind not in "iu"):
        raise ValueError("provide one integer reset category per calibration and evaluation episode")
    queried = np.unique(evaluation_ids)
    factors = np.ones(actions.shape)
    for label in queried:
        local_calibration = calibration_ids == label
        local_evaluation = evaluation_ids == label
        if local_calibration.any():
            factors[local_evaluation] = _calibrated_factors(compatible[local_calibration], retained[local_evaluation],
                                                           alpha / len(queried), hidden_odds_limit)
    return factors
