"""Run finite-family protected probes that maximize the chance of a unique certificate."""

from functools import cache

import numpy as np

from wide_transfer.offline_protected_query_design import HORIZON, MOVES, WORLDS, graph, posterior_value


FULL = (1 << len(WORLDS)) - 1


def partition(mask, exact, one_error):
    """Split compatible hypotheses by their terminal payoff category."""
    return mask & ~(exact | one_error), mask & one_error, mask & exact


@cache
def prepared(budget, horizon):
    layers, outcomes = graph(horizon)
    masks = np.arange(FULL+1)
    singleton = np.array([int(mask.bit_count()==1) for mask in range(FULL+1)],dtype=object)
    values = [singleton]
    cases = [tuple(partition(masks, exact, one_error)) for exact,one_error in outcomes]
    for _ in range(budget-1):
        values.append(posterior_value(layers,cases,values[-1],graded=True))
    return layers,outcomes,values


class ProbeCertificate:
    """Use authenticated delivered commands and the three calibrated payoff categories."""

    def __init__(self, budget, *, horizon=HORIZON):
        if budget<1 or horizon<1:
            raise ValueError('a protected query budget and horizon must be positive')
        self.steps, self.worlds = horizon, FULL
        self.remaining = budget
        self.layers, self.outcomes, self.values = prepared(budget,horizon)
        self.table = None

    def certificate(self):
        """Return the unique compatible controller parameterization if one is known."""
        if self.worlds.bit_count()==1:
            return WORLDS[self.worlds.bit_length()-1]
        return None

    def begin(self):
        if self.table is not None or not self.worlds or not self.remaining or self.certificate() is not None:
            raise ValueError('a protected probe requires an unresolved viable family and remaining budget')
        tail = self.values[self.remaining-1]
        values = [sum(tail[subset] for subset in partition(self.worlds,exact,one_error))
                  for exact,one_error in self.outcomes]
        table = []
        for choices in reversed(self.layers):
            picks, current = [], []
            for branches in choices:
                selected = tuple(max(range(len(options)),key=lambda i: values[options[i]]) for options in branches)
                picks.append(selected)
                current.append(sum(values[options[choice]] for options,choice in zip(branches,selected,strict=True)))
            values = current
            table.append(picks)
        self.table = table[::-1]
        self.step, self.node = 0, 0

    def action(self, parity):
        if self.table is None or self.step>=self.steps or parity not in (0,1):
            raise ValueError('an open probe needs a current binary parity report')
        return MOVES[self.table[self.step][self.node][parity]]

    def record(self, parity, executed):
        self.action(parity)
        move = MOVES.index(executed)
        self.node = self.layers[self.step][self.node][parity][move]
        self.step += 1

    def finish(self, payout_category):
        if self.table is None or self.step!=self.steps or payout_category not in (0,1,2):
            raise ValueError('record an authenticated payoff category after a complete probe')
        self.remaining -= 1
        exact, one_error = self.outcomes[self.node]
        self.worlds = partition(self.worlds,exact,one_error)[payout_category]
        self.table = None
        return bool(self.worlds)
