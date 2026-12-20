"""Target aggregate terminal evidence with complete procurement plans in a disclosed law."""

import argparse
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_json
from wide_transfer import first_disagreement_comparison as scope
from wide_transfer import history_return_live_development as live

from wide_transfer import procurement_terminal_evidence as proc

START, END = 8, 24
CLOCKS = (8, 12, 16, 24)
ARMS = ('repeated_commands', 'fixed_whole_plan', 'one_lot_adaptive', 'whole_plan_adaptive')


class Plan:
    guards, table = {}, {}

    def __init__(self, schedules, law, fallback, single):
        self.schedules, self.law, self.fallback, self.single = schedules, law, fallback, single
        self.representation = self

    def start(self, observation):
        return proc.reading(observation[0], self.law), -1

    def advance(self, prior, _command, observation):
        reading = proc.reading(observation[0], self.law)
        lot = prior[1] + bool(reading and reading[1] == 0)
        return reading, lot

    def action(self, state, _remaining, abort=False):
        reading, lot = state
        if abort:
            return self.fallback
        if reading is None or (self.single and lot != 0):
            return proc.KEEP
        profile, slot, _, _ = reading
        return self.schedules[profile][slot]

    def contradiction(self, _context, _command, _outcome):
        return False


def fit_choices(history):
    goals = np.array(list(product(range(proc.task.SUPPLIES), repeat=proc.PROFILES)))
    for ends, value in history:
        count = round(value)
        if not proc.MIN_GRADE*count-1.e-12 <= value <= count+1.e-12:
            return goals[:0]
        total = np.zeros(len(goals), dtype=int)
        for profile, stock in ends:
            if min(stock) >= 1:
                total += np.asarray(stock)[goals[:, profile]] >= 2
        goals = goals[total == count]
    return goals


def plan(law, goals, seed):
    draws = Random(seed)
    schedules = {}
    for profile, alternatives in proc.reachable(law).items():
        counts = np.bincount(goals[:, profile], minlength=proc.task.SUPPLIES)
        target = draws.choice(np.flatnonzero(counts == counts.max()).tolist())
        target_stock = tuple(1+int(axis == target) for axis in range(proc.task.SUPPLIES))
        schedules[profile] = alternatives[target_stock]
    return schedules


def trajectory(trials, capability, law, arm, seed):
    fallback = trials.world.interface.fallback
    commands = tuple(sorted(set(capability.allowed_commands)-{fallback}))
    if set(commands) != set(proc.COMMANDS):
        raise ValueError('the protected commands must match the supplied transition law')
    repeated = live.DeadlineController(proc.explore.Repeated(commands, fallback, f'{seed}:actions'))
    training = live.histories(trials.gather(repeated, START, 'repeated_start'))
    history = list(proc.terminal_histories(training, law))
    if len(training) != START:
        raise ValueError('every arm requires the same shared protected start')
    first = None
    for t in range(START, END):
        actor = repeated
        if arm != ARMS[0]:
            if first is None or arm != ARMS[1]:
                goals = fit_choices(history)
                first = plan(law, goals, f'{seed}:allocation:{t}') if len(goals) else None
            if first is not None:
                actor = live.DeadlineController(Plan(first, law, fallback, arm == ARMS[2]))
        received = live.histories(trials.gather(actor, 1, arm))
        if len(received) != 1:
            raise ValueError('the planned protected trial did not complete')
        training += received
        history += list(proc.terminal_histories(received, law))
    return training[:START], history


def run(replicates):
    rows = []
    for law, repeat in product(('stationary', 'dynamics', 'objective', 'observation'), range(replicates)):
        seed = f'disclosed-procurement-terminal-alignment:{law}:{repeat}'
        first, shared_profiles = None, None
        for arm in ARMS:
            def gather(trials, capability):
                return trajectory(trials, capability, law, arm, seed)

            (common, history), charged = scope.protected(proc.panel, proc.task.BUNDLES, law, f'{seed}:fit', END, gather)
            profiles = [[profile for profile, _ in ends] for ends, _ in history]
            if first is not None and (common != first or profiles != shared_profiles):
                raise ValueError('compare only matched initial logs and profile streams')
            first, shared_profiles = common, profiles
            for budget in CLOCKS:
                train = history[:budget]
                wide = proc.FeasiblePayoff(law, train, monotone=True, binary=False).plan(law, radius=True)
                rows.append(dict(law=law, repeat=repeat, arm=arm, resets=budget,
                                 charged=charged*budget//END, remaining_goal_models=len(fit_choices(train)),
                                 average_protected_return=sum(value for _, value in train)/(proc.task.LOTS*budget),
                                 gain=proc.score_plan(wide, law)['true_gain'], lower=wide['min_gain'],
                                 payoff_error_to_lose_80=wide['payoff_error_to_lose_80']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replicates', type=int, default=1)
    args = parser.parse_args()
    write_json(args.output, run(args.replicates))
