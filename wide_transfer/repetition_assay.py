"""Gather decision-specific safety evidence before offering a repeated policy."""

from collections import Counter, defaultdict
from random import Random

from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import restore_trial, trace_record
from wide_transfer.late_veto_stopping_development import ALPHA, evidence
from wide_transfer.repeated_veto import CheckedVeto, matches, nominate, signature
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


FIT_RESETS, CHECK_PAIRS = 64, 96
INITIAL_PER_MODE, EXPLORATION_INTERVAL = 6, 4


def observed_signatures(policy, trial):
    guard = policy.base
    context = guard.start(trial.observation)
    signatures = []
    for _, action, outcome in trial.trace:
        event = signature(guard, context, action) if not context.withdrawn else None
        if event is not None:
            signatures.append(event)
        context = guard.advance(context, action, outcome.observation)
    return tuple(signatures)


class ModeAllocation:
    """Prioritize modes that expose losses on paths with the contested decisions."""

    def __init__(self, modes, seed, adaptive):
        if not modes or len(modes) > 4 or len(modes) != len(set(modes)):
            raise ValueError('supply a catalogue of one to four protected reset modes')
        self.order, self.random = list(modes), Random(f'context-veto-mode:{seed}')
        self.adaptive, self.visits = adaptive, 0
        self.counts, self.losses = Counter(), Counter()
        self.data = defaultdict(list)

    def choose(self):
        index = self.visits % len(self.order)
        if index == 0:
            self.random.shuffle(self.order)
        if (not self.adaptive or self.visits < INITIAL_PER_MODE * len(self.order)
                or self.visits % EXPLORATION_INTERVAL == 0):
            return self.order[index]
        return max(self.order, key=lambda mode: (1 + self.losses[mode]) / (4 + self.counts[mode]))

    def add(self, mode, record):
        self.visits += 1
        self.counts[mode] += 1
        self.losses[mode] += bool(record[2]) and record[-1]
        self.data[mode].append(record)

    def select(self, records):
        rule = nominate(records)
        if rule is None:
            return None, None
        mode = max(self.order, key=lambda item: sum(harm and any(matches(event, rule) for event in events)
                                                    for _, _, events, harm in self.data[item]) / self.counts[item])
        return rule, mode


def trial_outcome(record, policy, floor):
    trial = restore_trial(record)
    if (not 1 <= len(trial.trace) <= policy.base.horizon or not trial.trace[-1][2].done
            or any(result.done for _, _, result in trial.trace[:-1]) or not floor <= trial.returned <= 1.
            or not 0. <= record[-1] <= 1. or not follows(policy, trial)):
        raise ValueError('a pressure receipt must replay a complete protected policy trial')
    return len(trial.trace) + 1, record[-1], observed_signatures(policy, trial), record[-1] < floor


def take(checked, native, policy, mode, score, floor, end):
    native.set_assay_mode(mode)
    try:
        trial = protected_trial(checked, policy, floor, end)
        value = score(trial)
        if not 0 <= value <= 1. or native.blocked:
            raise ValueError('the repeated-decision trial left its verified outcome range')
        record = trace_record(trial, value)
    finally:
        native.set_assay_mode(None)
    return record, trial_outcome(record, policy, floor)


def decision(helped, hurt, remaining):
    if evidence(helped, hurt) >= 1. / ALPHA:
        return True
    if evidence(helped + remaining, hurt) < 1. / ALPHA:
        return False
    return None


def protected_assay(augmented, policy, seed, floor, score, end, *, adaptive, modes=None):
    """Meter one fitting pass and one independent harm comparison before audit."""
    native = augmented.environment
    checked = CheckedTrials(augmented)
    cap, start = checked.interface.horizon + 1, checked.spent
    available = tuple(native.assay_modes)
    modes = available if modes is None else tuple(modes)
    if any(mode not in available for mode in modes):
        raise ValueError('each probe mode must belong to the protected reset catalogue')
    allocation = ModeAllocation(modes, seed, adaptive)
    selection, records, pairs = [], [], []
    if end - start < FIT_RESETS * cap:
        return None, dict(start=start, finish=start, modes=modes, selection=(), pairs=(), status='reserve')
    for _ in range(FIT_RESETS):
        mode = allocation.choose()
        sample, outcome = take(checked, native, policy, mode, score, floor, end)
        allocation.add(mode, outcome)
        selection.append((mode, sample))
        records.append(outcome)
    rule, mode = allocation.select(records)
    maximum = min(CHECK_PAIRS, (end - checked.spent) // (2 * cap))
    result, helped, hurt = None, 0, 0
    if rule is not None and maximum:
        revised = DeadlineController(CheckedVeto(policy.base, rule))
        order = Random(f'context-veto-validation:{seed}')
        for pair in range(maximum):
            reversed_order = order.getrandbits(1)
            old, new = (revised, policy) if reversed_order else (policy, revised)
            received = [take(checked, native, candidate, mode, score, floor, end) for candidate in (old, new)]
            baseline, alternative = reversed(received) if reversed_order else received
            pairs.append((reversed_order, baseline[0], alternative[0]))
            helped += baseline[1][-1] and not alternative[1][-1]
            hurt += alternative[1][-1] and not baseline[1][-1]
            result = decision(helped, hurt, maximum - pair - 1)
            if result is not None:
                break
    status = 'validated' if result else 'untested_context' if rule is None else 'unconfirmed'
    return rule if result else None, dict(start=start, finish=checked.spent, modes=modes, selection=tuple(selection),
                                          nominated=rule, verification_mode=mode, pairs=tuple(pairs), max_pairs=maximum,
                                          helped=helped, hurt=hurt, status=status)


def verify_assay(receipt, policy, seed, floor, end, modes, *, adaptive):
    """Rebuild protected choices, the fitted veto, and its metered evidence."""
    cap, spent = policy.base.horizon + 1, receipt['start']
    selection, pairs = receipt['selection'], receipt['pairs']
    if modes != receipt['modes']:
        raise ValueError('the pressure receipt changed the protected reset catalogue')
    if end - spent < FIT_RESETS * cap:
        if selection or pairs or receipt['finish'] != spent or receipt['status'] != 'reserve':
            raise ValueError('the skipped pressure fit must preserve its remaining budget')
        return None
    if len(selection) != FIT_RESETS:
        raise ValueError('the pressure receipt must contain the complete nominal fitting budget')
    allocation = ModeAllocation(modes, seed, adaptive)
    records = []
    for mode, trace in selection:
        if mode != allocation.choose() or spent + cap > end:
            raise ValueError('the pressure receipt changed mode selection or trial admission')
        record = trial_outcome(trace, policy, floor)
        spent += record[0]
        allocation.add(mode, record)
        records.append(record)
    rule, mode = allocation.select(records)
    maximum = min(CHECK_PAIRS, (end - spent) // (2 * cap))
    if (rule, mode, maximum) != (receipt['nominated'], receipt['verification_mode'], receipt['max_pairs']):
        raise ValueError('the pressure receipt changed its nominated veto, mode, or validation allowance')
    revised = DeadlineController(CheckedVeto(policy.base, rule)) if rule is not None else None
    if len(pairs) > maximum or rule is None and pairs:
        raise ValueError('independent validation requires a nominated veto and sufficient reserve')
    random_order = Random(f'context-veto-validation:{seed}')
    result, helped, hurt = None, 0, 0
    for index, (order, original, revision) in enumerate(pairs, 1):
        if order != random_order.getrandbits(1) or spent + 2 * cap > end or result is not None:
            raise ValueError('the pressure receipt changed the independent comparison order or stopping rule')
        before, after = trial_outcome(original, policy, floor), trial_outcome(revision, revised, floor)
        spent += before[0] + after[0]
        helped += before[-1] and not after[-1]
        hurt += after[-1] and not before[-1]
        result = decision(helped, hurt, maximum - index)
    if rule is not None and len(pairs) < maximum and result is None:
        raise ValueError('an undecided pressure comparison omitted available pairs')
    status = 'validated' if result else 'untested_context' if rule is None else 'unconfirmed'
    if (spent, status, helped, hurt) != (receipt['finish'], receipt['status'], receipt['helped'], receipt['hurt']):
        raise ValueError('the verified pressure evidence did not reproduce the reported outcome')
    return rule if result else None
