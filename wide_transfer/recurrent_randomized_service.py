"""Use randomized feedback proposals within metered, protected recurrent service."""

from collections import Counter
from itertools import product
from random import Random
from statistics import mean

from wide_transfer import recurrent_feedback_expansion as reached
from wide_transfer import recurrent_randomized_history as randomized
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.history_repair_study import tuples
from wide_transfer.recurrent_context_support import supported_split
from wide_transfer.recurrent_context_transfer_evaluation import control as reached_control
from wide_transfer.recurrent_option_learning import ANY, GLOBAL_TARGET, MIN_GAIN, SCREEN_RESETS, discover, fit, pressures, subset_review
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


TAG = 'randomized_history'
SELECTION_RESETS = 8
PRESSURE_RESETS = 4
LIFT = .02


def encode(rules, split):
    time, token = split
    return tuple(((TAG, time, token, *key), (command,)) for key, command in sorted(rules.items()))


def is_randomized(rules):
    return bool(rules and rules[0][0][0] == TAG)


def control(reference, horizon, rules, *, evidence=False):
    if not is_randomized(rules):
        return reached_control(reference, horizon, rules, evidence=evidence)
    tuples_rules = tuples(rules)
    _, time, token, *_ = tuples_rules[0][0]
    check, lookup = (time, token), {}
    for (tag, age, first, parity, reading, group), (command,) in tuples_rules:
        if tag != TAG or (age, first) != check or (parity, reading, group) in lookup:
            raise ValueError('each feedback map needs a common early split and unique public keys')
        lookup[parity, reading, group] = command
    return DeadlineController(randomized.projection.ProjectedController(reference, lookup, check,
                                                                        'joint_history', evidence=evidence))


def sample(world, reader, reference, capability, actions, split, deadline, floor, score, seed):
    mode = capability.catalogue.ordinary
    commands = (None, *actions)
    cap = reader.interface.horizon+1
    visits, rows = Counter(), []

    def trial(assignment):
        actor = DeadlineController(randomized.projection.ProjectedController(reference, assignment, split,
                                                                              'joint_history', evidence=True))
        evidence, raw, _, verified = authenticated_reset(world, reader, actor, mode, floor, score)
        if not verified:
            raise reached.UnverifiedReset
        return randomized.readings(evidence), raw

    # Reserve enough complete fitting trials for both early groups before collecting the pilot.
    remaining = (deadline-reader.spent)//cap
    if remaining < randomized.PILOT+48 or not actions:
        return (), commands, (), 0
    for index in range(randomized.PILOT):
        path, _ = trial(randomized.Assignment(f'{seed}:pilot:{index}', commands))
        visits.update({(age % 2, reading) for age, reading in enumerate(path[1:], 1)})
    ordered = sorted(visits.items(), key=lambda item: (-item[1], item[0]))
    keys = tuple(key for key, count in ordered[:randomized.MAX_KEYS] if count >= 4)
    supported = frozenset(keys)
    for index in range(min(randomized.FIT, (deadline-reader.spent)//cap)):
        assignment = randomized.Assignment(f'{seed}:fit:{index}', commands, supported)
        path, raw = trial(assignment)
        group = len(path) >= 2 and randomized.projection.branch(path[:2], split)
        rows.append(randomized.Probe(group, assignment, raw))
    return rows, commands, keys, sum(row.raw < floor for row in rows)


def shortlist(world, reader, reference, capability, proposed, baseline, floor, score, seed):
    mode = capability.catalogue.ordinary
    horizon = reader.interface.horizon
    challenger = control(reference, horizon, proposed, evidence=True)
    incumbent = control(reference, horizon, baseline, evidence=True) if baseline else None
    actors = [incumbent, challenger]
    rng = Random(f'randomized-service-selection:{seed}')
    observed = [[], []]
    retained = True
    for _ in range(SELECTION_RESETS):
        first = rng.getrandbits(1)
        for side in (first, 1-first):
            actor = actors[side]
            if actor is None:
                observed[side].append(floor)
                continue
            _, raw, _, verified = authenticated_reset(world, reader, actor, mode, floor, score)
            if not verified:
                raise reached.UnverifiedReset
            if raw < floor:
                if side == 1:
                    return None, retained
                actors[side] = None
                retained = False
                observed[side] = [floor]*len(observed[side])
                raw = floor
            observed[side].append(raw)
    gain = mean(observed[1])-floor
    lift = gain-(mean(observed[0])-floor)
    accepted = gain >= MIN_GAIN and (not retained or lift >= LIFT*(1.-floor))
    return gain if accepted else None, retained


def screen(world, reader, reference, capability, rules, floor, score, seed):
    actor = control(reference, reader.interface.horizon, rules, evidence=True)
    ordinary = capability.catalogue.ordinary
    modes = [mode for mode in pressures(capability) if mode != ordinary] * PRESSURE_RESETS
    Random(f'randomized-service-pressure:{seed}').shuffle(modes)
    for mode in modes:
        _, raw, _, verified = authenticated_reset(world, reader, actor, mode, floor, score)
        if not verified:
            raise reached.UnverifiedReset
        if raw < floor:
            return False
    return True


def build(world, reference, capability, deadline, seed, floor, score, *, condition=True):
    """Retain reached feedback on unsupported splits and fit assigned maps when a split is observed."""
    start = world.spent
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    cap = reader.interface.horizon+1
    prefixes, visits = [], Counter()

    def observe_reference(trial):
        if trial.trace and not trial.trace[0][2].done:
            prefixes.append((trial.observation, trial.trace[0][2].observation))
        visits.update({trial.observation, *(outcome.observation for _, _, outcome in trial.trace if not outcome.done)})
        return score(trial)

    keys, actions = discover(world, reference, capability, deadline, floor, observe_reference)
    single = tuple((action,) for action in actions)
    pairs = tuple((a, b) for a, b in product(actions, repeat=2) if a != b)
    programs = [(f'global-{index}', ((ANY, program),)) for index, program in enumerate((*single, *pairs))]

    def observe_global(trial):
        raw = score(trial)
        if raw >= floor:
            reached.record_readings(trial, visits)
        return raw

    choices, status, surveyed = reached.context.survey(world, reader, reference, capability, programs,
                                                     world.spent+(deadline-world.spent)//3, floor, observe_global)
    global_end = world.spent
    split = supported_split(prefixes)
    log = dict(start=start, global_charge=global_end-start, scope_charge=0, fit_charge=0, surveyed=surveyed,
               context_eligible=False, memory_source=0, history_probes=0, history_keys=0,
               history_source=0, history_probe_losses=0, history_selection=0, history_pressure=0, history_pressure_failed=False,
               feedback_revisions=0)
    if status != 'complete' or choices and choices[0][0] >= GLOBAL_TARGET*(1.-floor):
        return choices, status, log

    log['context_eligible'] = split is not None
    try:
        if split is not None:
            # Use equal fitting evidence for the two representations and a fresh ordinary selection block.
            pressure_reserve = (len(pressures(capability))-1)*PRESSURE_RESETS*cap
            source_end = deadline-2*SELECTION_RESETS*cap-pressure_reserve
            rows, commands, reached_keys, losses = sample(world, reader, reference, capability, actions, split,
                                                         source_end, floor, score, seed)
            log.update(history_probes=len(rows), history_keys=len(reached_keys), history_probe_losses=losses,
                       history_source=world.spent-global_end)
            fitted = randomized.fit(rows, reached_keys, commands, split, condition=condition) if rows else {}
            if fitted:
                rules = fitted if condition else {(*key, group): command for key, command in fitted.items() for group in (False, True)}
                proposed = encode(rules, split)
                before = world.spent
                gain, retained = shortlist(world, reader, reference, capability, proposed, choices[0][2] if choices else (),
                                           floor, score, seed)
                log['history_selection'] = world.spent-before
                if not retained:
                    choices = choices[1:]
                if gain is not None:
                    before = world.spent
                    passed = screen(world, reader, reference, capability, proposed, floor, score, seed)
                    log.update(history_pressure=world.spent-before, history_pressure_failed=not passed)
                    if passed:
                        choices = ((gain, 'randomized-history', proposed), *choices)
            return choices, 'complete', dict(log, fit_charge=world.spent-global_end-log['history_pressure'],
                                             scope_charge=log['history_pressure'])

        reserve = len(pressures(capability))*SCREEN_RESETS*cap*2
        incumbent = choices[0][2] if choices else ()
        revised_at = world.spent
        improved, accepted, evaluated = reached.revise(world, reference, capability, keys, single, incumbent,
                                                       visits, deadline-reserve, floor, score, seed, True)
        log.update(feedback_charge=world.spent-revised_at, feedback_revisions=accepted, feedback_candidates=evaluated)
        fitted = improved or fit(world, reference, keys, single, deadline-reserve, seed, floor, score)
        screened_at = world.spent
        scoped, status = subset_review(world, reader, reference, capability, fitted, deadline, floor, score)
        return tuple(sorted((*choices, *scoped), reverse=True)), status, dict(
            log, fit_charge=screened_at-global_end, scope_charge=world.spent-screened_at)
    except reached.UnverifiedReset:
        return (), 'mode_mismatch', dict(log, fit_charge=world.spent-global_end)
