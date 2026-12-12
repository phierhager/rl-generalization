"""Calculate operational harm bounds for randomized protected trials under hidden change."""

from dataclasses import dataclass
from math import inf

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class PressureRoles:
    ordinary: tuple[float, ...]
    protected: tuple[float, ...]
    modes: tuple[float, ...]
    stratum_upper: tuple[float, ...]
    amplification: float

    def first_loss_bound(self, operation):
        """Bound the chance that the first raw loss occurs in operation."""
        if not 0 <= operation <= 1:
            raise ValueError('operation must be a probability')
        if operation == 0. or self.amplification == inf:
            return 0.
        return operation / (operation + (1. - operation) * self.amplification)

    def operation_cap(self, risk):
        """Return the maximum operational assignment allowed by the first-loss bound."""
        if not 0 < risk < 1:
            raise ValueError('risk must lie strictly between zero and one')
        if self.amplification == inf:
            return 1.
        return risk * self.amplification / (1. - risk + risk * self.amplification)

    def cumulative_bound(self, operation, episodes, leases=1):
        """Allow a new lease after each protected loss, with a finite episode budget."""
        if not 0 <= operation <= 1 or type(episodes) is not int or episodes < 0 or type(leases) is not int or leases < 0:
            raise ValueError('provide an operational probability and nonnegative integer limits')
        ordinary = operation * np.asarray(self.ordinary)
        protected = (1. - operation) * np.asarray(self.protected)
        upper = np.asarray(self.stratum_upper)
        values = np.zeros(leases + 1)
        for _ in range(episodes):
            surviving = values[1:]
            effects = (1. - surviving[:, None]) * ordinary + (values[:-1, None] - surviving[:, None]) * protected
            values = np.r_[0., surviving + np.maximum(effects, 0.) @ upper]
        return float(values[-1])


def design_roles(ordinary, modes, stratum_upper):
    """Maximize worst-case pressure amplification on strata that can incur raw loss.

    Complete outcomes must share their conditional law within each stratum,
    even when the current law changes between or within episodes. Role and
    mode draws must be independent of those outcomes conditional on history.
    The stratum limits need separate evidence covering the admissible changes.
    """
    ordinary, modes, upper = (np.asarray(values, dtype=float) for values in (ordinary, modes, stratum_upper))
    if (ordinary.ndim != 1 or not ordinary.size or modes.ndim != 2 or modes.shape[1] != ordinary.size
            or not len(modes) or upper.shape != ordinary.shape
            or any(not np.all((values >= 0.) & (values <= 1.)) for values in (ordinary, modes, upper))
            or not np.isclose(ordinary.sum(), 1., rtol=0., atol=1e-12)
            or not np.allclose(modes.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError('provide ordinary and protected mixtures over the same bounded strata')
    possible = (ordinary > 0.) & (upper > 0.)
    if possible.any():
        count = len(modes)
        constraints = np.column_stack((-modes[:, possible].T, ordinary[possible]))
        total = np.r_[np.ones(count), 0.]
        objective = np.r_[np.zeros(count), -1.]
        result = linprog(objective, A_ub=constraints, b_ub=np.zeros(possible.sum()), A_eq=[total], b_eq=[1.],
                         bounds=(0., None), method='highs')
        if not result.success:
            raise ValueError(f'pressure role allocation failed with {result.message}')
        selection = np.maximum(result.x[:count], 0.)
        selection /= selection.sum()
        mixture = selection @ modes
        amplification = float(min(mixture[possible] / ordinary[possible]))
    else:
        selection = np.eye(1, len(modes))[0]
        mixture, amplification = modes[0], inf
    return PressureRoles(tuple(ordinary.tolist()), tuple(mixture.tolist()), tuple(selection.tolist()),
                         tuple(upper.tolist()), amplification)
