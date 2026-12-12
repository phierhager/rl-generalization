"""Search for later corrections while reserving independent comparison trials."""

from statistics import mean

from wide_transfer.feedback_composition import (
    CHALLENGE, COMPARISON, DISCOVERY, MAX_COMMANDS, MAX_CUES, MIN_MATCHES, RESERVE, ROUNDS,
    append, assignments, choose, compile_program, cutoff, nominate, screen, trace_record,
)
from wide_transfer.relative_monitor_transfer import checked_return


def comparison_reserve(count):
    return (1 + count) * COMPARISON + count * CHALLENGE


def discovery_budget(budget, commands):
    limits = {count: budget - comparison_reserve(count) - MIN_MATCHES * (1 + count * commands)
              for count in range(1, MAX_CUES + 1)}
    capacity = max((count for count, limit in limits.items() if limit >= DISCOVERY), default=0)
    return capacity, min(2 * DISCOVERY, limits[capacity]) if capacity else 0


def compare_corrections(window, reference, parent, start, corrections, seed, floor, score):
    if not corrections:
        return [], []
    horizon = window.interface.horizon
    trials = tuple(compile_program(reference, append(parent, start, corrections[:count]), horizon)
                   for count in range(len(corrections) + 1))
    comparison = [[] for _ in trials]
    for index in assignments(len(trials), COMPARISON, f'feedback-confirm:{seed}'):
        comparison[index].append(checked_return(window, trials[index], floor, score, True)[1])
    window.environment.set_challenge(True)
    try:
        challenge = [[checked_return(window, policy, floor, score, True)[1] for _ in range(CHALLENGE)]
                     for policy in trials[1:]]
    finally:
        window.environment.set_challenge(False)
    return comparison, challenge


def collect(window, reference, parent, seed, floor, score):
    """Use spare fitting trials to find a second cue or fit a smaller bank."""
    horizon = window.interface.horizon
    if parent is None or cutoff(parent) >= horizon - 1:
        return None
    commands = sorted(set(window.interface.protected) - {window.interface.fallback})[:MAX_COMMANDS]
    if not commands:
        return None
    start, before = cutoff(parent), window.spent
    budget = min(RESERVE, (window.deadline - before) // window.cap)
    capacity, limit = discovery_budget(budget, len(commands))
    if not capacity:
        return None

    def observe(policy):
        trial, raw = checked_return(window, policy, floor, score, True)
        return trace_record(trial, raw)

    base = compile_program(reference, parent, horizon)
    discovery = [observe(base) for _ in range(DISCOVERY)]
    cues = nominate(discovery, base, start)[:capacity]
    while len(cues) < capacity and len(discovery) < limit:
        discovery.append(observe(base))
        cues = nominate(discovery, base, start)[:capacity]

    options = tuple((cue, command) for cue in cues for command in commands)
    policies = (base, *(compile_program(reference, append(parent, start, (option,)), horizon) for option in options))
    rounds = min(ROUNDS, (budget - len(discovery) - comparison_reserve(len(cues))) // len(policies))
    order = assignments(len(policies), rounds, f'feedback-screen:{seed}') if options else ()
    log = tuple((index, observe(policies[index])) for index in order)
    estimates = screen(policies, log, mean(record[-1] for record in discovery))
    corrections = choose(options, estimates, floor)
    comparison, challenge = compare_corrections(window, reference, parent, start, corrections, seed, floor, score)
    return dict(start=start, discovery=tuple(discovery), cues=cues, options=options, log=log, estimates=estimates,
                corrections=corrections, comparison=comparison, challenge=challenge, interactions=window.spent - before)
