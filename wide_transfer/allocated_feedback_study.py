"""Replay wider cue discovery and its two protected screening stages."""

from statistics import mean

from wide_transfer import feedback_screen_reranking as extra
from wide_transfer.allocated_repair import ARMS
from wide_transfer.budgeted_feedback_discovery import comparison_reserve, discovery_budget
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import (
    ARMS as COMPOSITION, CHALLENGE, COMPARISON, DISCOVERY, MAX_COMMANDS, MAX_CUES, MIN_MATCHES, RESERVE, ROUNDS,
    append, assignments, choose, compile_program, cutoff, nominate, restore_trial, screen, select,
)
from wide_transfer.feedback_composition_study import check_screen, check_trace, normalized_program
from wide_transfer.trajectory_screen_development import follows


def estimates_match(actual, expected):
    return {key: tuple(values) for key, values in actual.items()} == expected


def assigned_screen(bank, log, rounds, seed, center):
    order = assignments(len(bank), rounds, seed) if rounds else ()
    if tuple(label for label, _ in log) != order or any(type(label) is not int for label, _ in log):
        raise ValueError('the screening receipt changed its protected randomized assignment')
    return screen(bank, log, center)


def wide_screen(reference, parent, horizon, start, base, discovery, commands, receipt, seed, floor):
    if len(discovery) != DISCOVERY:
        raise ValueError('the wider screen requires the original discovery sample')
    cues, options, bank = extra.candidate_bank(reference, parent, horizon, start, base, discovery, commands)
    center = mean(path[-1] for path in discovery)
    broad, focused = receipt['wide_log'], receipt['focused_log']
    reserve = MIN_MATCHES * (MAX_CUES + 1)
    rounds = min(ROUNDS, (extra.SCREEN_BUDGET - reserve) // len(bank)) if options else 0
    first = assigned_screen(bank, broad, rounds, f'feedback-broad:{seed}', center)
    preferred = extra.shortlist(options, first, floor)
    if not estimates_match(receipt['first'], first) or tuple(receipt['shortlist']) != preferred:
        raise ValueError('the focused screen did not use the replayed broad comparison')
    indices = (0, *(index + 1 for index in preferred))
    narrowed = tuple(bank[index] for index in indices)
    rounds = min(ROUNDS, (extra.SCREEN_BUDGET - len(broad)) // len(narrowed)) if preferred else 0
    second = assigned_screen(narrowed, focused, rounds, f'feedback-focused:{seed}', center)
    estimates = extra.combined_estimates(first, second, indices, len(broad), len(focused)) if preferred else second
    corrections = choose(tuple(options[index] for index in preferred), estimates, floor)
    return cues, options, estimates, corrections, (*broad, *focused)


def limited_screen(reference, parent, horizon, start, base, discovery, commands, receipt, seed, floor, budget):
    capacity, limit = discovery_budget(budget, len(commands))
    if not DISCOVERY <= len(discovery) <= limit:
        raise ValueError('the limited screen did not preserve its protected trial allowance')
    cues = nominate(discovery, base, start)[:capacity]
    if len(cues) < capacity and len(discovery) != limit:
        raise ValueError('cue discovery stopped with space for another protected observation')
    if any(len(nominate(discovery[:index], base, start)) >= capacity for index in range(DISCOVERY, len(discovery))):
        raise ValueError('cue discovery continued after filling the available bank')
    options = tuple((cue, command) for cue in cues for command in commands)
    bank = (base, *(compile_program(reference, append(parent, start, (option,)), horizon) for option in options))
    rounds = min(ROUNDS, (budget - len(discovery) - comparison_reserve(len(cues))) // len(bank)) if options else 0
    log = receipt['log']
    estimates = assigned_screen(bank, log, rounds, f'feedback-screen:{seed}', mean(path[-1] for path in discovery))
    return cues, options, estimates, choose(options, estimates, floor), log


def verify_screen(panel, record, identity, seed, arm, lease):
    if arm != ARMS[2]:
        check_screen(panel, record, identity, seed, COMPOSITION[1], lease)
        return
    repair, ledger = record['repair'], record['budget']
    parent, receipt = repair['parent'], repair['feedback']
    family, law, _ = identity
    spec = panel.families[family]
    horizon, floor = spec.horizon, spec.baseline
    cap = horizon + 1
    started = repair['feedback_start']
    spent = ledger['fit_finished'] - started
    budget = min(RESERVE, (ledger['fit_deadline'] - started) // cap)
    native = panel.construct(family, law, 0, f'allocated-feedback-replay:{seed}')
    try:
        reference = DeadlineController(panel.reference(native))
        commands = sorted(set(native.interface.protected) - {native.interface.fallback})[:MAX_COMMANDS]
    finally:
        native.close()
    capacity, _ = discovery_budget(budget, len(commands))
    eligible = parent is not None and cutoff(parent) < horizon - 1 and (budget == RESERVE or capacity and commands)
    if bool(receipt) != bool(eligible) or not repair['event_start'] <= started <= ledger['fit_finished']:
        raise ValueError('the feedback screen changed its metered eligibility')
    if receipt is None:
        if spent:
            raise ValueError('an absent screen used protected interactions')
    else:
        base, start = compile_program(reference, parent, horizon), cutoff(parent)
        discovery = receipt['discovery']
        if receipt['start'] != start or any(not follows(base, restore_trial(path)) for path in discovery):
            raise ValueError('the feedback receipt did not follow its declared predecessor')
        calls = (reference, parent, horizon, start, base, discovery, commands, receipt, seed, floor)
        if budget == RESERVE:
            cues, options, estimates, corrections, log = wide_screen(*calls)
        else:
            cues, options, estimates, corrections, log = limited_screen(*calls, budget)
        if (cues != tuple(receipt['cues']) or options != tuple(map(tuple, receipt['options']))
                or not estimates_match(receipt['estimates'], estimates) or corrections != tuple(map(tuple, receipt['corrections']))):
            raise ValueError('the logged protected evidence did not reproduce the chosen corrections')
        comparable, challenged = receipt['comparison'], receipt['challenge']
        groups = len(corrections)
        if (len(comparable) != (groups + 1 if groups else 0) or len(challenged) != groups
                or any(len(values) != COMPARISON for values in comparable)
                or any(len(values) != CHALLENGE for values in challenged)
                or any(not 0. <= value <= 1. for trials in (*comparable, *challenged) for value in trials)):
            raise ValueError('the independent comparison and challenge changed their reserved trial counts')
        paths = (*discovery, *(path for _, path in log))
        for path in paths:
            check_trace(path, horizon)
        known = sum(1 + len(trace) for _, trace, _ in paths)
        comparison_episodes = (1 + groups) * COMPARISON + groups * CHALLENGE if groups else 0
        if (spent != receipt['interactions'] or known + 2 * comparison_episodes > spent
                or spent > known + cap * comparison_episodes or len(paths) + comparison_episodes > budget):
            raise ValueError('the feedback receipts exceed their complete protected episode reserve')
    wanted = normalized_program(select(parent, receipt, COMPOSITION[1], floor))
    if normalized_program(repair['candidate']) != wanted or lease is not None and normalized_program(lease[0]) != wanted:
        raise ValueError('the independent audit tested a different feedback proposal')
