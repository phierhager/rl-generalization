"""Compare payoff identification in disclosed, finite procurement laws."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_json
from wide_transfer import checked_representation_teacher_capacity_development as data
from wide_transfer import live_action_history_scope_transfer_external as panel
from wide_transfer import live_action_history_scope_transfer_external_tasks as task
from wide_transfer import local_scope_action_history as memory
from wide_transfer import repeated_history_assignment_development as explore
from wide_transfer.scope_monitor_tasks import KEEP

PROFILES, BUDGETS = 6, (8, 16, 48, 96)
COMMANDS, EMPTY = (KEEP, *task.COMMANDS), (0,)*task.SUPPLIES
SEED = 'disclosed-procurement-guard-exact-dec20'
MIN_GRADE, MEAN_GRADE = .985, .9925
CAP = task.QuotaProcurement.ceiling - task.QuotaProcurement.baseline


def reading(raw, law):
    if law == 'observation':
        raw = task.QuotaProcurement.decode_observation(raw)
    if not raw:
        return None
    code, stock = raw-1, []
    for _ in range(task.SUPPLIES):
        code, count = divmod(code, 3)
        stock.append(count)
    group, budget = divmod(code, task.BUDGET+1)
    profile, slot = divmod(group, task.SLOTS)
    return profile, slot, tuple(reversed(stock)), budget


def step(stock, budget, profile, slot, command, law):
    return ((stock, budget) if command == KEEP else
            task.procure(stock, budget, profile, slot, task.COMMANDS.index(command), law))


@cache
def reachable(law):
    endpoints = {}
    for profile in range(PROFILES):
        terms = {}
        for commands in product(COMMANDS, repeat=task.SLOTS):
            stock, budget = EMPTY, task.BUDGET
            for slot, command in enumerate(commands):
                stock, budget = step(stock, budget, profile, slot, command, law)
            terms.setdefault(stock, commands)
        endpoints[profile] = terms
    return endpoints


def terminal_histories(episodes, law):
    for words, commands, raw in episodes:
        previous, ends, seen = None, [], 0
        for word, command in zip(words[:-1], commands, strict=True):
            decoded = reading(word, law)
            if decoded is None:
                continue
            profile, slot, stock, budget = decoded
            if slot == 0:
                if (stock, budget) != (EMPTY, task.BUDGET):
                    raise ValueError('each lot must reset its available stock and tokens')
                previous = None
            elif (profile, slot, stock, budget) != previous:
                raise ValueError('every observed intermediate state must match the supplied transition law')
            seen += 1
            following = step(stock, budget, profile, slot, command, law)
            if slot == task.SLOTS-1:
                ends.append((profile, following[0]))
            previous = (profile, slot+1, *following)
        if len(ends) != task.LOTS or seen != task.LOTS*task.SLOTS:
            raise ValueError('record the last stock of each real lot and every commitment slot')
        value = task.LOTS * (raw - task.QuotaProcurement.baseline) / CAP
        if not -1.e-12 <= value <= task.LOTS + 1.e-12:
            raise ValueError('the protected raw return must be within the declared envelope')
        yield ends, value


class FeasiblePayoff:
    def __init__(self, law, history, *, monotone, binary, feasible_stocks=None):
        self.available = reachable(law) if feasible_stocks is None else feasible_stocks
        planned = {(profile, state) for profile, terms in self.available.items() for state in terms}
        logged = {key for ends, _ in history for key in ends}
        self.keys = tuple(sorted(planned | logged))
        self.index = {key: number for number, key in enumerate(self.keys)}
        self.eye = np.eye(len(self.keys))
        x = np.zeros((len(history), len(self.keys)))
        target = []
        for row, (ends, value) in enumerate(history):
            for key in ends:
                x[row, self.index[key]] += 1
            target.append(value)
        y = np.array(target)
        self.bounds = [(0., float(state != EMPTY)) for _, state in self.keys]
        if binary:
            integer = y.round()
            if np.any(y < MIN_GRADE*integer-1.e-12) or np.any(y > integer+1.e-12):
                raise ValueError('the terminal payoff disagrees with the binary lot model')
            self.arguments = dict(A_eq=x, b_eq=integer)
            constraints, limits = [], []
        else:
            self.arguments = {}
            constraints, limits = [x, -x], [y/MIN_GRADE+1.e-12, -y+1.e-12]
        if monotone:
            rows = []
            for index, (profile, state) in enumerate(self.keys):
                for axis in range(task.SUPPLIES):
                    successor = tuple(x + (j == axis) for j, x in enumerate(state))
                    higher = self.index.get((profile, successor))
                    if higher is not None:
                        rows.append(self.eye[index] - self.eye[higher])
            if rows:
                constraints.append(np.array(rows))
                limits.append(np.zeros(len(rows)))
        if constraints:
            self.arguments.update(A_ub=np.vstack(constraints), b_ub=np.concatenate(limits))
        self.observation_constraints = 0 if binary else 2 * len(history)

    def lower(self, direction):
        fit = linprog(direction, bounds=self.bounds, **self.arguments)
        if not fit.success:
            raise ValueError(f'the candidate payoff class is infeasible or the LP failed: {fit.message}')
        return float(fit.fun)

    def collapse_radius(self, direction, target):
        """Find the smallest per-episode slack that admits a payoff below target."""
        inequalities, limits = self.arguments['A_ub'], self.arguments['b_ub']
        tolerance = np.zeros(len(limits) + 1)
        tolerance[:self.observation_constraints] = -task.LOTS
        features = np.column_stack((np.vstack((inequalities, direction)), tolerance))
        objective = np.r_[np.zeros_like(direction), 1.]
        result = linprog(objective, A_ub=features, b_ub=np.r_[limits, target / MIN_GRADE],
                         bounds=[*self.bounds, (0., None)])
        if not result.success:
            raise ValueError(f'the gain threshold slack program failed: {result.message}')
        return float(result.fun)

    def plan(self, *, radius=False):
        maximizers, individually = [], []
        for profile, terms in sorted(self.available.items()):
            choices = [self.index[profile, state] for state in terms]
            lower, winner = max((self.lower(self.eye[i]), -i) for i in choices)
            maximizers.append(-winner)
            individually.append(lower)
        direction = self.eye[maximizers].mean(axis=0)
        joint = self.lower(direction)
        if joint + 1.e-9 < mean(individually):
            raise ValueError('the group lower bound must dominate the separable bounds')
        result = dict(min_gain=MIN_GRADE*joint, separable_gain=MIN_GRADE*mean(individually),
                      selected=[list(self.keys[i][1]) for i in maximizers])
        if radius:
            result['payoff_error_to_lose_80'] = self.collapse_radius(direction, .80)
        return result


def score_plan(plan, law):
    gain = MEAN_GRADE * mean(task.fulfill(stock, profile, law) for profile, stock in enumerate(plan['selected']))
    if gain + 1.e-9 < plan['min_gain']:
        raise ValueError('the disclosed worst-case model set must include the actual payoff')
    return dict(plan, true_gain=gain)


def quotas(law, history):
    goals = np.array(list(product(range(task.SUPPLIES), repeat=PROFILES)))
    for ends, value in history:
        integer = round(value)
        if not MIN_GRADE*integer-1.e-12 <= value <= integer+1.e-12:
            raise ValueError('terminal payoff is outside the binary-grade envelope')
        count = np.zeros(len(goals), dtype=int)
        for profile, stock in ends:
            if min(stock) >= 1:
                count += np.asarray(stock, dtype=int)[goals[:, profile]] >= 2
        goals = goals[count == integer]
    declared = tuple((i+(law == 'objective'))%task.SUPPLIES for i in range(PROFILES))
    if declared not in map(tuple, goals):
        raise ValueError('the disclosed quota objective must survive every observed protected payoff')
    known = np.all(goals == goals[0], axis=0)
    return dict(goal_models=len(goals), identified_profiles=int(known.sum()), true_gain=MEAN_GRADE*float(known.mean()))


def encode(profile, slot, stock, resources, law):
    code = (profile*task.SLOTS + slot)*(task.BUDGET+1) + resources
    for value in stock:
        code = 3*code + value
    code += 1
    if law == 'observation':
        unit = task.QuotaProcurement
        return (unit.scale * code + unit.offset) % unit.modulus
    return code


def visits(profile, sequence, law):
    stock, resources = EMPTY, task.BUDGET
    for slot, command in enumerate(sequence):
        reading = encode(profile, slot, stock, resources, law)
        yield reading, command
        stock, resources = step(stock, resources, profile, slot, command, law)
    yield stock, resources


def frontier(allowed, law):
    @cache
    def optimal(profile, stock, resources, slot):
        if slot == task.SLOTS:
            return bool(task.fulfill(stock, profile, law))
        word = encode(profile, slot, stock, resources, law)
        return any(optimal(profile, *step(stock, resources, profile, slot, command, law), slot+1)
                   for command in COMMANDS if command == KEEP or allowed(word, command))

    return [optimal(profile, EMPTY, task.BUDGET, 0) for profile in range(PROFILES)]


def enumerate_releases(allowed, law):
    result = []
    for profile in range(PROFILES):
        passed = 0
        for commands in product(COMMANDS, repeat=task.SLOTS):
            *history, (stock, _) = visits(profile, commands, law)
            if task.fulfill(stock, profile, law) and all(a == KEEP or allowed(w, a) for w, a in history):
                passed += 1
        result.append(passed)
    return result


def assess_support(episodes, allowed, horizon, law):
    trials = list(episodes)
    observations = {word for readings, _, _ in trials for word in readings}
    raw_pairs = {(word, action) for readings, actions, _ in trials for word, action in zip(readings[:-1], actions, strict=True)}
    used, _ = memory.action_capacity(trials, allowed, task.QuotaProcurement, law, horizon, 96, labels=False)
    chosen = frozenset(used.labels)
    supports = (
        ('any_action', lambda x, a: True),
        ('learner_readings', lambda x, a: x in chosen),
        ('all_observed_readings', lambda x, a: x in observations),
        ('observed_pairs', lambda x, a: (x, a) in raw_pairs),
    )
    results = {}
    for label, support in supports:
        feasible = frontier(support, law)
        counted = enumerate_releases(support, law)
        if feasible != [bool(count) for count in counted]:
            raise AssertionError('Bellman frontier and complete sequence enumeration disagreed')
        results[label] = dict(gain=MEAN_GRADE*mean(feasible), viable_profiles=sum(feasible), successful_command_schedules=counted)
    return dict(known_readings=len(observations), learner_readings=len(chosen), raw_pairs=len(raw_pairs),
                positive_resets=sum(payoff > task.QuotaProcurement.baseline for _, _, payoff in trials), results=results)


def run():
    def scout(_, commands, fallback):
        return explore.Repeated(commands, fallback, f'{SEED}:actions')

    results = {}
    for law in ('stationary', 'dynamics', 'objective', 'observation'):
        with patch.object(data, 'panel', panel):
            (episodes, commands, horizon), charge = data.collect(task.BUNDLES, law, f'{SEED}:{law}', BUDGETS[-1], scout)
        if charge != len(episodes)*horizon or set(commands) != set(COMMANDS):
            raise ValueError('the design requires common legal commands and charged resets')
        histories = list(terminal_histories(episodes, law))
        cases = []
        for size in BUDGETS:
            train = histories[:size]
            results_by_model = {}
            for name, flag, binary in (('stock_return', False, False), ('monotone_stock_return', True, False),
                                        ('binary_stock_return_relaxation', True, True)):
                fitted = FeasiblePayoff(law, train, monotone=flag, binary=binary).plan()
                results_by_model[name] = score_plan(fitted, law)
            results_by_model['known_three_quota_class'] = quotas(law, train)
            support = assess_support(episodes[:size], commands, horizon, law)
            cases.append(dict(resets=size, charge=size*horizon, accrual=results_by_model, support=support))
        results[law] = cases
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    write_json(parser.parse_args().output, run())
