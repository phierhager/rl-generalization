"""Allocate protected map fitting to histories with measurable return support."""

from functools import partial
from itertools import islice, permutations
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import checked_return_map_development as live


REFERENCE, SCREEN, MATCHED, PRIMARY = 'full_map', 'return_screen', 'screen_and_reference', 'screen_and_schedules'
ARMS = REFERENCE, SCREEN, MATCHED, PRIMARY
TAG = 'checked_paid_command_schedule'
PREFIX, REQUIRED_WINS, WIN_MARGIN = 24, 3, .05
SCHEDULES, PROBE_REPEATS, CHECKS, POLICY_MARGIN = 8, 4, 5, .10


class ClockTable(live.maps.Table):
    @staticmethod
    def start(_observation):
        return 0

    def advance(self, age, _command, _observation):
        return age + 1


def clock_actor(commands, reference):
    return live.simple.DeadlineController(ClockTable(commands, reference.fallback))


def bank_from(records, commands, floor, seed):
    rewarded = sorted((raw, number, trial) for number, (trial, raw) in enumerate(records)
                      if raw - floor >= WIN_MARGIN * (1. - floor))
    tapes = []
    for _, _, trial in reversed(rewarded):
        _, path = live.maps.evidence.words_and_commands(trial, include_terminal=True)
        if path:
            tapes.append(path)
    choices = list(commands)
    Random(f'{seed}:balanced-command-cycles').shuffle(choices)
    cycles = list(islice(permutations(choices), SCHEDULES))
    tapes = list(dict.fromkeys(tapes))[:SCHEDULES//2]
    schedules = tuple(dict.fromkeys((*tapes, *cycles)))[:SCHEDULES]
    return schedules


def search_schedules(trials, reference, commands, logs, seed, *, matched, counters):
    passive = getattr(trials, 'passive_schedule_commands', ())
    active = tuple(command for command in commands if command not in passive)
    cycles = active if len(passive) == 1 and len(active) >= 2 else commands
    candidates = bank_from(logs, cycles, trials.floor, seed)
    first = trials.world.spent
    safe = live.simple.DeadlineController(reference)
    best = ()
    if matched:
        trials.gather(safe, len(candidates)*PROBE_REPEATS, 'reference_at_schedule_search')
    else:
        observed = []
        for plan in candidates:
            records = trials.gather(clock_actor(plan, reference), PROBE_REPEATS, 'checked_command_schedule_search')
            if len(records) != PROBE_REPEATS:
                break
            result = mean(raw for _, raw in records)
            observed.append((result, plan))
        if observed:
            value, tape = max(observed)
            if value - trials.floor >= POLICY_MARGIN * (1. - trials.floor):
                best = tape
    results = trials.gather(clock_actor(best, reference) if best else safe, CHECKS, 'complete_schedule_check')
    counters['schedule_charge'] += trials.world.spent-first
    if best and len(results) == CHECKS:
        if mean(raw for _, raw in results) - trials.floor >= POLICY_MARGIN * (1. - trials.floor):
            counters['schedule_proposals'] += 1
            return (((TAG, True, best), ()),)
    return ()


def map_trials(trials, reference, capability, seed, *, placebo, counts, arm, counters):
    boundary = live.service.learner.prior.boundary
    reserve = boundary.PASSIVE + boundary.RANDOM + 12
    maps = live.maps
    planned = len(maps.WIDTHS) * maps.REPEATS
    if trials.available() < planned + maps.CHECK + reserve:
        return ()
    first, saved = trials.world.spent, len(trials.receipts)
    commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    rng = Random(f'{seed}:live-occupancy-assignment')
    widths = list(maps.WIDTHS) * maps.REPEATS
    rng.shuffle(widths)

    def gather(block):
        records = []
        for width in block:
            plan = tuple(rng.choice(commands) for _ in range(width))
            sample = trials.sample(maps.actor(plan, reference), 'randomized_context_map')
            if sample is None:
                break
            records.append(sample)
        return records

    prefix = gather(widths[:PREFIX])
    wins = sum(raw - trials.floor >= WIN_MARGIN * (1. - trials.floor) for _, raw in prefix)
    if wins < REQUIRED_WINS:
        counters['stopped'] += int(len(prefix) == PREFIX)
        counts['map_trials'] += len(trials.receipts)-saved
        counts['map_charge'] += trials.world.spent-first
        if trials.clean and len(prefix) == PREFIX and arm in (MATCHED, PRIMARY):
            return search_schedules(trials, reference, commands, prefix, seed, matched=arm == MATCHED, counters=counters)
        return ()

    records = [*prefix, *gather(widths[PREFIX:])]
    table, _, _ = maps.nominate(records, commands, trials.floor) if len(records) == planned else ((), None, None)
    safe = live.simple.DeadlineController(reference)
    values = trials.gather(maps.actor(table, reference) if table else safe, maps.CHECK, 'complete_map_check')
    counts['map_trials'] += len(trials.receipts)-saved
    counts['map_charge'] += trials.world.spent-first
    if table and len(values) == maps.CHECK:
        if mean(raw for _, raw in values) - trials.floor >= live.simple.CHECK_GAIN*(1.-trials.floor):
            return (((live.TAG, True, table), ()),)
    return ()


def retain_schedule(trials, reference, capability, seed, archive, *, inherited, use_signal, window_counts, mode, counts):
    if archive and archive[0][0][0][0] == TAG:
        rules, gain = archive
        actor = clock_actor(rules[0][0][2], reference)
        values = trials.gather(actor, CHECKS, 'checked_schedule_archive')
        if len(values) == CHECKS and mean(raw for _, raw in values) - trials.floor >= .8 * gain:
            return rules, 'policy_rechecked'
        if not trials.clean:
            return (), 'unverified_paid_schedule'
        archive = None
    evidence = live.service.cadence.evidence
    gather = evidence.gather

    def capture(source, actor, count, stage):
        result = gather(source, actor, count, stage)
        if source is trials and stage == 'preview_reference' and result is not None:
            trials.passive_schedule_commands = frozenset(int(command) for command in result[1].ravel())
        return result

    with patch.object(evidence, 'gather', capture):
        rules, status = inherited(trials, reference, capability, seed, archive, use_signal=use_signal,
                                  window_counts=window_counts, mode=mode, counts=counts)
    return rules, 'paid_schedule_candidate' if rules and rules[0][0][0] == TAG else status


def evaluate(design, identity, arm, *, namespace):
    counters = dict(stopped=0, schedule_charge=0, schedule_proposals=0)
    if arm == REFERENCE:
        case, stages = live.evaluate(design, identity, 'return_map', namespace=namespace)
    else:
        inherited = live.restore

        def restore(reference, horizon, rules, *, evidence=False):
            if rules[0][0][0] == TAG:
                return clock_actor(rules[0][0][2], reference)
            return inherited(reference, horizon, rules, evidence=evidence)

        prior = live.service.learner.prior
        routes = (*prior.DECLARED_ROUTES, TAG)
        with (patch.multiple(live, discover=partial(map_trials, arm=arm, counters=counters), restore=restore,
                             collect=partial(retain_schedule, inherited=live.collect)),
              patch.object(prior, 'DECLARED_ROUTES', routes)):
            case, stages = live.evaluate(design, identity, 'return_map', namespace=namespace)
    outcome, = case['arms'].values()
    if not outcome.get('refused'):
        outcome['return_map_evidence'] = dict(stages, **counters)
    return case
