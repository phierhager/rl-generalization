"""Nominate checked terminal stock plans without a known payoff scale or quota class."""

from collections import Counter
from dataclasses import dataclass
from random import Random

import numpy as np
from scipy.optimize import linprog

from wide_transfer import checked_inventory_effects as effects
from wide_transfer import checked_inventory_policy as agents
from wide_transfer import checked_inventory_readout as readings

ALLOWANCE = .025
MIN_ROWS = 4


@dataclass(frozen=True)
class Nomination:
    plans: agents.InventoryPlans
    targets: dict
    lower: float
    observed: int
    forecast: tuple


def records(evidence, model, anchor):
    """Collect known terminal stock directions while accounting for unknown endpoints."""
    samples = []
    chart = model.layout
    for words, commands, reward in evidence:
        events = []
        for word, command in zip(words[:-1], commands, strict=True):
            if word == chart.idle:
                continue
            decoded = chart.decode(word)
            if decoded is None:
                break
            events.append((decoded, command))
        else:
            if not events or len(events) % chart.phases:
                continue
            ends = []
            for index, (reading, command) in enumerate(events):
                if reading.phase != index%chart.phases:
                    break
                successors = model.next_states(reading.context, reading.phase, command, reading.stock, reading.budget, anchor)
                if reading.phase == chart.phases-1:
                    stocks = frozenset(stock for stock,_ in successors)
                    if len(stocks) != 1:
                        break
                    ends.append((reading.context,next(iter(stocks))))
                elif successors:
                    next_event = events[index+1][0]
                    if next_event.context != reading.context or (next_event.stock,next_event.budget) not in successors:
                        break
            else:
                samples.append((ends,reward))
    return samples


class Returns:
    def __init__(self, feasible, history, floor, empty, ceiling=1., *, monotone=True):
        self.available = feasible
        self.scale, self.floor = ceiling-floor, floor
        reachable = {(p,stock) for p, plans in sorted(feasible.items()) for stock in plans}
        existing = {key for ends,_ in history for key in ends}
        self.keys = sorted(reachable | existing)
        self.index = {key:i for i,key in enumerate(self.keys)}
        self.bounds = [(0.,float(stock != empty)) for _,stock in self.keys]
        self.unit = np.eye(len(self.keys))
        ordered = []
        for i,(p,stock) in enumerate(self.keys):
            for j in range(len(stock) if monotone else 0):
                higher = (p,tuple(count+(k==j) for k,count in enumerate(stock)))
                if higher in self.index:
                    ordered.append(self.unit[i]-self.unit[self.index[higher]])
        X = np.array([self.direction(keys) for keys,_ in history])
        observed = np.array([(value-floor)/self.scale for _,value in history])
        self.constraints = np.vstack((X,-X,*ordered))
        self.limits = np.r_[observed+ALLOWANCE,-observed+ALLOWANCE,np.zeros(len(ordered))]

    def direction(self, ends):
        x = np.zeros(len(self.keys))
        for key in ends:
            x[self.index[key]] += 1./len(ends)
        return x

    def extreme(self, x):
        result = linprog(x,A_ub=self.constraints,b_ub=self.limits,bounds=self.bounds)
        return float(result.fun) if result.success else None

    def current_plan(self):
        midpoint = self.extreme(np.zeros(len(self.keys)))
        if midpoint is None:
            return None, 0.
        chosen = {}
        for profile, plans in sorted(self.available.items()):
            worst, index = max((self.extreme(self.unit[self.index[profile,stock]]),-self.index[profile,stock])
                               for stock in plans)
            chosen[profile] = self.keys[-index][1]
        contrast = self.direction(tuple(chosen.items()))
        return chosen, self.extreme(contrast)


def nominate(evidence, commands, anchor, floor, *, model=None, vocabulary=None):
    if model is None:
        split = len(evidence)//2
        charts = readings.layouts(evidence[:split], evidence[split:], anchor)
        if len(charts) != 1:
            return None
        model, _ = effects.identify(charts[0], evidence, commands, anchor, complete=False, set_valued=True)
        if model is None:
            return None
    history = records(evidence,model,anchor)
    if len(history)<2*MIN_ROWS:
        return None
    plans = agents.InventoryPlans(model, anchor, vocabulary)
    profiles = sorted({profile for keys,_ in history for profile,_ in keys})
    feasible = plans.starts(profiles)
    half = len(history)//2
    tested = 0
    source = Returns(feasible,history[:half],floor,plans.empty)
    if source.extreme(np.zeros(len(source.keys))) is None:
        return None
    for keys, value in history[half:]:
        if any(key not in source.index for key in keys):
            continue
        x = source.direction(keys)
        observed = (value-floor)/source.scale
        if observed < source.extreme(x)-ALLOWANCE or observed > -source.extreme(-x)+ALLOWANCE:
            return None
        tested += 1
    if tested < MIN_ROWS:
        return None
    terminal = Returns(feasible,history,floor,plans.empty)
    targets,lower = terminal.current_plan()
    return Nomination(plans, targets, lower, len(history), (tested, len(history)-half)) if targets and lower>0. else None


def reachable_plans(model, evidence, anchor):
    charts = model.layout
    available = sorted({r.context for words,_,_ in evidence for word in words[:-1]
                        if (r:=charts.decode(word)) is not None})
    plans = agents.InventoryPlans(model, anchor)
    return plans, plans.starts(available)


def optimistic_targets(model, history, seed):
    explored = Counter(key for ends,_ in history for key in ends)
    rng = Random(seed)
    result = {}
    for profile, feasible in sorted(model.available.items()):
        maximal = [stock for stock in feasible
                   if not any(stock != other and all(x <= y for x,y in zip(stock,other,strict=True)) for other in feasible)]
        def appeal(stock):
            point = model.unit[model.index[profile,stock]]
            high = round(-model.extreme(-point),10)
            low = round(model.extreme(point),10)
            count = explored[profile,stock]
            return high, high-low, -count, rng.random()
        result[profile] = max(sorted(maximal),key=appeal)
    return result
