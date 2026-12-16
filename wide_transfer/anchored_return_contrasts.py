"""Estimate scoped action contrasts while retaining a productive continuation."""

from hashlib import sha256
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import evidence_selected_control as evidence
from wide_transfer import randomized_return_rules as source
from wide_transfer.envelope_learner import DeadlineController


TAG = 'anchored_return_contrasts'
INCUMBENT, UNIFORM, ANCHORED = 'incumbent', 'uniform_continuation', 'anchored_continuation'
ARMS = INCUMBENT, UNIFORM, ANCHORED
BLOCKS, FIT_RESETS, SCREEN_REPEATS = 3, 96, 8
REFINEMENT_BUDGET = 18000


def incumbent(reference, horizon, program, *, evidence):
    if program:
        return source.restore(reference, horizon, program, evidence=evidence)
    return DeadlineController(reference)


class ContinuedScout:
    guards, table = {}, {}

    def __init__(self, base, commands, horizon, seed, anchored):
        self.base, self.commands, self.fallback = base, commands, base.fallback
        self.representation, self.anchored = base.representation, anchored
        self.horizon = horizon
        self.random = Random(f'continuation-actions:{seed}')
        self.window = 0
        self.assignments = ()

    def prepare(self, window):
        self.window = window
        self.assignments = tuple(self.random.choice(self.commands) for _ in range(self.horizon))

    def in_window(self, age):
        return min(BLOCKS - 1, age * BLOCKS // self.horizon) == self.window

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        age = self.horizon - remaining
        if self.in_window(age) or not self.anchored:
            return self.assignments[age]
        return self.base.action(context, remaining)


class Refined:
    guards, table = {}, {}

    def __init__(self, base, tables, rare, cuts, recorded):
        self.base, self.fallback, self.representation = base, base.fallback, self
        self.tables = tuple(dict(rows) for rows in tables)
        self.rare, self.cuts, self.recorded = frozenset(rare), cuts, recorded

    def token(self, observation):
        return observation[0] if self.recorded else observation

    def start(self, observation):
        token = self.token(observation)
        return source.History(0, token, token), self.base.representation.start(observation)

    def advance(self, context, action, observation):
        history, previous = context
        return history.advance(self.token(observation), self.rare), self.base.representation.advance(previous, action, observation)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        history, previous = context
        for table, key in reversed(tuple(zip(self.tables, history.keys(self.cuts), strict=True))):
            if key in table:
                return table[key]
        return self.base.action(previous, remaining)


def restore(reference, horizon, rules, *, evidence=False):
    header = rules[0][0]
    if header[0] != TAG:
        return source.restore(reference, horizon, rules, evidence=evidence)
    _, base, tables, rare, cuts = header
    return DeadlineController(Refined(incumbent(reference, horizon, base, evidence=evidence), tables, rare, cuts, evidence))


def fit_initial(world, reference, capability, deadline, seed, floor):
    original = source.encoders
    observed = []

    def remember(samples):
        encoded = original(samples)
        observed.append(encoded)
        return encoded

    with patch.object(source, 'encoders', remember):
        programs, details = source.fit(world, reference, capability, deadline, seed, floor, lambda _: world.raw)
    return programs[source.HISTORY], next(iter(observed), None), details


def refine(world, reference, capability, program, encoded, seed, arm):
    """Use the same assigned windows in both arms and test the complete result fresh."""
    horizon = world.interface.horizon
    floor = world.baseline
    trials = evidence.Trials(world, capability, REFINEMENT_BUDGET, floor, lambda _: world.raw)
    result = dict(status='initial_evidence_unresolved', charge=0, fit_resets=0, screen_resets=0,
                  supported_rules=0, chosen=False, screen_lift=None)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    if encoded is None or trials.available() < FIT_RESETS + 2 * SCREEN_REPEATS:
        return program, result

    rare, cuts = encoded
    base = incumbent(reference, horizon, program, evidence=True)
    scout = ContinuedScout(base, commands, horizon, seed, arm == ANCHORED)
    actor = DeadlineController(scout)
    windows = list(range(BLOCKS)) * (FIT_RESETS // BLOCKS)
    Random(f'continuation-windows:{seed}').shuffle(windows)
    assigned = []
    for window in windows:
        scout.prepare(window)
        observed = trials.sample(actor, 'localized_action')
        if observed is None:
            break
        trial, payout = observed
        words, actions = evidence.words_and_commands(trial, include_terminal=True)
        # Retain public history for every decision. Only assigned commands enter the contrasts.
        interventions = tuple(action if action in commands and scout.in_window(age) else None
                              for age, action in enumerate(actions))
        assigned.append((tuple(words), interventions, payout - floor))

    selected = program
    if trials.clean and len(assigned) == FIT_RESETS and all(type(token) is int for words, _, _ in assigned for token in words):
        recommendations = source.contrast_tables(assigned, commands, reference.fallback, rare, cuts)
        tables = tuple(recommendations[feature] if feature != 'constant' else () for feature in source.FEATURES)
        comparison = (((TAG, program, tables, rare, cuts), ()),)
        actors = base, restore(reference, horizon, comparison, evidence=True)
        order = [0, 1] * SCREEN_REPEATS
        Random(f'continuation-policy-screen:{seed}').shuffle(order)
        returns = [], []
        for index in order:
            screened = trials.sample(actors[index], 'frozen_patch_screen')
            if screened is None:
                break
            returns[index].append(screened[1] - floor)
        if trials.clean:
            lift = mean(returns[1]) - mean(returns[0])
            supported = sum(map(len, tables))
            selected = comparison if supported and lift >= source.MIN_CONTRAST else program
            result.update(screen_lift=lift, supported_rules=supported, chosen=selected is comparison)

    charge = world.spent - trials.start
    if charge != sum(receipt[2] for receipt in trials.receipts):
        raise ValueError('every refinement trial must appear in the charged ledger')
    if not trials.clean:
        selected = ()
    status = ('invalid_reset' if any(not row[3] for row in trials.receipts)
              else 'protected_loss' if not trials.clean else 'complete')
    result.update(status=status, charge=charge, fit_resets=sum(row[0] == 'localized_action' for row in trials.receipts),
                  screen_resets=sum(row[0] == 'frozen_patch_screen' for row in trials.receipts),
                  evidence_sha256=sha256(repr((assigned, trials.receipts)).encode()).hexdigest())
    return selected, result
