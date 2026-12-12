"""Propose protected feedback from public observations that need to persist."""

from collections import Counter, defaultdict
from itertools import combinations, product
from unittest.mock import patch

import numpy as np

from wide_transfer import recurrent_feedback_expansion as reached
from wide_transfer import recurrent_randomized_service as source
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.history_repair_study import tuples
from wide_transfer.recurrent_option_learning import ANY, GLOBAL_TARGET, discover, pressures
from wide_transfer.recurrent_randomized_history import Assignment, Probe, model, readings
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


TAG = 'persistent_event_feedback'
ANCHOR_RESETS, PILOT_RESETS = 16, 24
MAX_CONTEXTS, MAX_FIT_RESETS = 24, 128
MIN_FIT_RESETS = 24


def temporal_footprints(histories, min_episodes, max_occupancy):
    reachable = Counter()
    occurrences = defaultdict(Counter)
    resets = Counter()
    for history in histories:
        resets.update(set(history))
        for age, observation in enumerate(history):
            reachable[age] += 1
            occurrences[observation][age] += 1
    decisions = reachable.total()
    footprints = {}
    for observation, times in occurrences.items():
        if resets[observation] < min_episodes or times.total() > decisions * max_occupancy:
            continue
        footprints[observation] = {age: count / reachable[age] for age, count in times.items()}
    return footprints


def overlap(first, second, tolerance=0):
    left, right = sorted(first.items()), sorted(second.items())
    start = end = 0
    shared = 0.
    while start < len(left) and end < len(right):
        age, first_mass = left[start]
        other, second_mass = right[end]
        if age + tolerance < other:
            start += 1
        elif other + tolerance < age:
            end += 1
        else:
            matched = min(first_mass, second_mass)
            shared += matched
            if first_mass <= second_mass:
                start += 1
            else:
                left[start] = age, first_mass-matched
            if second_mass <= first_mass:
                end += 1
            else:
                right[end] = other, second_mass-matched
    return shared / min(sum(first.values()), sum(second.values()))


def disjoint_event_groups(training, validation, *, min_episodes=6, max_occupancy=.12, similarity=.70, tolerance=0):
    """Return candidate groups with matching age footprints in both evidence folds."""
    first = temporal_footprints(training, min_episodes, max_occupancy)
    second = temporal_footprints(validation, min_episodes, max_occupancy)
    adjacency = {obs: {obs} for obs in first.keys() & second.keys()}
    for left, right in combinations(adjacency, 2):
        if min(overlap(first[left], first[right], tolerance), overlap(second[left], second[right], tolerance)) >= similarity:
            adjacency[left].add(right)
            adjacency[right].add(left)

    groups = []
    unexplored = set(adjacency)
    while unexplored:
        component = {unexplored.pop()}
        unexpanded = list(component)
        while unexpanded:
            linked = adjacency[unexpanded.pop()] - component
            component.update(linked)
            unexpanded.extend(linked)
        unexplored.difference_update(component)
        if len(component) > 1 and all(adjacency[observation] == component for observation in component):
            groups.append(tuple(sorted(component)))
    return tuple(sorted(groups))


class EventMemory:
    def __init__(self, groups):
        self.groups = tuple(tuple(group) for group in groups)
        self.update_index = {}
        for index, group in enumerate(self.groups):
            for observation in group:
                if observation in self.update_index:
                    raise ValueError('persistent event groups must use distinct observations')
                self.update_index[observation] = index

    def start(self):
        return (None,)*len(self.groups)

    def update(self, state, observation):
        index = self.update_index.get(observation)
        if index is None:
            return state
        return state[:index]+(observation,)+state[index+1:]


class PersistentFeedback:
    """Condition a protected deviation on the current reading and retained observations."""

    guards, table = {}, {}

    def __init__(self, reference, groups, assignments, support, *, evidence=False):
        self.reference = reference
        self.memory = EventMemory(groups)
        self.assignments = assignments
        self.support = None if support is None else frozenset(support)
        self.evidence = evidence
        self.representation = self
        self.fallback = reference.fallback

    def public(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        reading = self.public(observation)
        state = self.memory.update(self.memory.start(), reading)
        original = self.reference.representation.start(reading)
        return original, reading, state

    def advance(self, context, action, observation):
        original, _, state = context
        reading = self.public(observation)
        continued = self.reference.representation.advance(original, action, reading)
        return continued, reading, self.memory.update(state, reading)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        original, reading, state = context
        key = (reading, *state)
        if self.support is not None and key not in self.support:
            return self.reference.action(original, remaining)
        assigned = self.assignments.get((*key, False))
        return self.reference.action(original, remaining) if assigned is None else assigned


def reached_keys(memory, observations):
    state = memory.start()
    for reading in observations:
        state = memory.update(state, reading)
        if None not in state:
            yield reading, *state


def stable_key(key):
    return tuple((value is not None, value) for value in key)


def encode_policy(groups, commands, continuation=()):
    metadata = (TAG, tuple(tuple(sorted(group)) for group in groups), tuples(continuation))
    return ((metadata, ()), *(((TAG, *key), (commands[key],)) for key in sorted(commands, key=stable_key)))


def decode_policy(reference, rules, *, evidence=False, restore_continuation=None):
    head, *entries = tuples(rules)
    if len(head[0]) != 3 or head[0][0] != TAG or head[1]:
        raise ValueError('persistent feedback must declare its event groups and continuation')
    _, groups, continuation = head[0]
    if continuation:
        if restore_continuation is None:
            raise ValueError('restore the fixed continuation before applying event feedback')
        reference = restore_continuation(continuation)
    choices = {}
    for (tag, *key), commands in entries:
        if tag != TAG or len(key) != len(groups)+1 or len(commands) != 1 or tuple(key) in choices:
            raise ValueError('persistent feedback requires distinct supported keys and single commands')
        choices[tuple(key)] = commands[0]
    assignments = {(*key, False): command for key, command in choices.items()}
    return PersistentFeedback(reference, groups, assignments, choices, evidence=evidence)


def sample_assignments(world, reader, reference, capability, memory, commands, floor, score, deadline, seed,
                       *, pilot_resets, max_keys, max_fits, reference_histories=()):
    cap = reader.interface.horizon + 1
    remaining = (deadline-reader.spent)//cap
    if remaining < pilot_resets + MIN_FIT_RESETS or not memory.groups:
        return [], {}

    ordinary = capability.catalogue.ordinary
    visits = Counter()

    def observe(assignment, supported):
        actor = PersistentFeedback(reference, memory.groups, assignment, supported, evidence=True)
        trial, value, _, authenticated = authenticated_reset(world, reader, DeadlineController(actor),
                                                               ordinary, floor, score)
        if not authenticated:
            raise reached.UnverifiedReset
        return trial, value

    for index in range(pilot_resets):
        trial, _ = observe(Assignment(f'{seed}:pilot:{index}', commands), None)
        visits.update(set(reached_keys(memory, readings(trial))))
    anchors = Counter()
    for history in reference_histories:
        anchors.update(set(reached_keys(memory, history)))
    selected = {key: max(visits[key], count) for key, count in anchors.most_common(max_keys//2) if count >= 4}
    unused = [(key, count) for key, count in visits.most_common() if key not in selected and count >= 4]
    selected.update(unused[:max_keys-len(selected)])
    if not selected:
        return [], {}

    fit = []
    allowed = frozenset(selected)
    for index in range(min(max_fits, (deadline-reader.spent)//cap)):
        assignment = Assignment(f'{seed}:fit:{index}', commands)
        _, value = observe(assignment, allowed)
        fit.append(Probe(False, assignment, value))
    return fit, selected


def project_effects(probes, visits, commands):
    """Compare full and pooled context policies using the same randomized probes."""
    if len(probes) < MIN_FIT_RESETS or not visits:
        return {}, {}
    keys = tuple(visits)
    effects = model(probes, keys, commands)
    pooled_sums = {}
    context_rules = {}
    for key, scores in zip(keys, effects, strict=True):
        best = int(np.argmax(scores))
        if commands[best] is not None:
            context_rules[key] = commands[best]
        current = key[0]
        if current not in pooled_sums:
            pooled_sums[current] = np.zeros(len(commands))
        pooled_sums[current] += visits[key]*scores

    marginal = {reading: commands[int(np.argmax(scores))] for reading, scores in pooled_sums.items()}
    pooled_rules = {key:marginal[key[0]] for key in keys if marginal[key[0]] is not None}
    return context_rules, pooled_rules


def make_builder(*, contextual, timing_tolerance=0, reference_anchor=False,
                 incumbent_context=False):
    old_control = source.control

    def control(reference, horizon, rules, *, evidence=False):
        if rules and rules[0][0][0] == TAG:
            def restore_continuation(continuation):
                return old_control(reference, horizon, continuation, evidence=False)

            policy = decode_policy(reference, rules, evidence=evidence,
                                   restore_continuation=restore_continuation)
            return DeadlineController(policy)
        return old_control(reference, horizon, rules, evidence=evidence)

    def build(world, reference, capability, deadline, seed, floor, score):
        if capability is None or not permits_exploration(world.interface, floor):
            raise ValueError('persistent feedback needs authenticated protected exploration')
        start = world.spent
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        cap = reader.interface.horizon + 1
        passive = []

        def capture(trial):
            passive.append((trial.observation, *(outcome.observation
                                                 for _, _, outcome in trial.trace if not outcome.done)))
            return score(trial)

        _, actions = discover(world, reference, capability, deadline, floor, capture)
        singles = tuple((action,) for action in actions)
        pairs = tuple((left, right) for left, right in product(actions, repeat=2) if left != right)
        programs = [(f'global-{index}', ((ANY, program),)) for index, program in enumerate((*singles, *pairs))]
        choices, status, surveyed = reached.context.survey(world, reader, reference, capability, programs,
                                                         world.spent+(deadline-world.spent)//3, floor, score)
        after_survey = world.spent
        receipt = dict(start=start, global_charge=after_survey-start, scope_charge=0, fit_charge=0, surveyed=surveyed,
                       event_groups=(), event_probe_charge=0, event_probes=0, event_history_keys=0,
                       event_positive_probes=0, event_raw_losses=0, event_selection_charge=0,
                       event_pressure_rejected=False,
                       event_anchor_charge=0, event_incumbent_context=False)
        if status != 'complete' or choices and choices[0][0] >= GLOBAL_TARGET*(1.-floor):
            return choices, status, receipt
        groups = disjoint_event_groups(passive[::2], passive[1::2], tolerance=timing_tolerance)
        receipt['event_groups'] = groups
        if not groups:
            return choices, status, receipt

        reserve = (2 * source.SELECTION_RESETS + (len(pressures(capability))-1) * source.PRESSURE_RESETS) * cap
        try:
            anchor_histories = passive if reference_anchor else ()
            continuation = ()
            working_reference = reference
            incumbent = choices[0][2] if choices else ()
            required = (ANCHOR_RESETS + PILOT_RESETS + MIN_FIT_RESETS) * cap
            if incumbent_context and incumbent and world.spent + required <= deadline - reserve:
                continuation = incumbent
                working_reference = old_control(reference, reader.interface.horizon, continuation, evidence=False)
                actor = old_control(reference, reader.interface.horizon, continuation, evidence=True)
                anchor_histories = []
                ordinary = capability.catalogue.ordinary
                for _ in range(ANCHOR_RESETS):
                    trial, raw, _, verified = authenticated_reset(world, reader, actor, ordinary, floor, score)
                    if not verified:
                        raise reached.UnverifiedReset
                    if raw < floor:
                        return choices[1:], 'complete', dict(receipt, fit_charge=world.spent-after_survey)
                    anchor_histories.append(readings(trial))
                receipt.update(event_anchor_charge=world.spent-after_survey,event_incumbent_context=True)
            before_probe = world.spent
            resets, keys = sample_assignments(
                world, reader, working_reference, capability, EventMemory(groups), (None,*actions), floor, score,
                deadline-reserve, seed,
                pilot_resets=PILOT_RESETS, max_keys=MAX_CONTEXTS, max_fits=MAX_FIT_RESETS,
                reference_histories=anchor_histories)
            receipt.update(event_probe_charge=world.spent-before_probe, event_probes=len(resets),
                           event_history_keys=len(keys), event_positive_probes=sum(row.raw>floor for row in resets),
                           event_raw_losses=sum(row.raw<floor for row in resets))
            dynamic, pooled = project_effects(resets, keys, (None,*actions))
            fitted = dynamic if contextual else pooled
            if not fitted:
                return choices, status, dict(receipt, fit_charge=world.spent-after_survey)

            proposed = encode_policy(groups, fitted, continuation)
            selection = world.spent
            with patch.object(source, 'control', control):
                gain, retained = source.shortlist(world, reader, reference, capability, proposed, incumbent, floor, score, seed)
                receipt['event_selection_charge'] = world.spent-selection
                if not retained:
                    choices = choices[1:]
                if gain is None:
                    return choices, status, dict(receipt, fit_charge=world.spent-after_survey)
                pressure_start = world.spent
                passed = source.screen(world, reader, reference, capability, proposed, floor, score, seed)
            receipt.update(scope_charge=world.spent-pressure_start, fit_charge=pressure_start-after_survey,
                           event_pressure_rejected=not passed)
            if passed:
                choices = ((gain, 'randomized-event-history', proposed), *choices)
            return choices, status, receipt
        except reached.UnverifiedReset:
            return (), 'mode_mismatch', dict(receipt, fit_charge=world.spent-after_survey)

    return build, control
