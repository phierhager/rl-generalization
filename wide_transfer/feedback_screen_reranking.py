"""Use protected returns to rank observed cues before choosing two rules."""

from statistics import mean

from wide_transfer.budgeted_feedback_discovery import compare_corrections, comparison_reserve
from wide_transfer.feedback_composition import (
    DISCOVERY, MAX_COMMANDS, MAX_CUES, MIN_GAIN, MIN_MATCHES, RESERVE, ROUNDS,
    append, assignments, choose, compile_program, cutoff, restore_trial, screen, trace_record,
)
from wide_transfer.feedback_cue_ranking import observed_entries
from wide_transfer.relative_monitor_transfer import checked_return
from wide_transfer.trajectory_screen_development import follows


SEARCH_CUES = 2 * MAX_CUES
SCREEN_BUDGET = RESERVE - DISCOVERY - comparison_reserve(MAX_CUES)


def shortlist(options, estimates, floor):
    ranked = sorted(range(len(options)), key=lambda index: -estimates['gains'][index + 1])
    selected = {}
    for index in ranked:
        cue, _ = options[index]
        exposure = estimates['exposures'][index + 1]
        if (exposure and estimates['minima'][index + 1] >= floor
                and estimates['gains'][index + 1] > MIN_GAIN):
            selected.setdefault(cue, index)
            if len(selected) == MAX_CUES:
                break
    return tuple(selected.values())


def combined_estimates(first, second, indices, first_count, second_count):
    count = first_count + second_count
    return dict(gains=tuple((first_count * first['gains'][index] + second_count * second['gains'][rank]) / count
                            for rank, index in enumerate(indices)),
                exposures=tuple(first['exposures'][index] + second['exposures'][rank]
                                for rank, index in enumerate(indices)),
                minima=tuple(min(first['minima'][index], second['minima'][rank])
                             for rank, index in enumerate(indices)))


def candidate_bank(reference, parent, horizon, start, base, discovery, commands):
    observed, rank = observed_entries(discovery, base, start)
    cues = tuple(cue for cue in rank if observed[cue] >= MIN_MATCHES)[:SEARCH_CUES]
    bank, options = [base], []
    paths = tuple(restore_trial(record) for record in discovery)
    for cue in cues:
        for command in commands:
            option = cue, command
            policy = compile_program(reference, append(parent, start, (option,)), horizon)
            if any(not follows(policy, path) for path in paths):
                options.append(option)
                bank.append(policy)
    return cues, tuple(options), tuple(bank)


def collect(window, reference, parent, seed, floor, score):
    horizon = window.interface.horizon
    if parent is None or cutoff(parent) >= horizon - 1 or window.spent + RESERVE * window.cap > window.deadline:
        return None
    start, before = cutoff(parent), window.spent

    def observe(policy):
        trial, raw = checked_return(window, policy, floor, score, True)
        return trace_record(trial, raw)

    def randomized_trials(policies, rounds, label):
        order = assignments(len(policies), rounds, f'feedback-{label}:{seed}')
        return tuple((index, observe(policies[index])) for index in order)

    base = compile_program(reference, parent, horizon)
    discovery = tuple(observe(base) for _ in range(DISCOVERY))
    commands = sorted(set(window.interface.protected) - {window.interface.fallback})[:MAX_COMMANDS]
    cues, options, bank = candidate_bank(reference, parent, horizon, start, base, discovery, commands)

    center = mean(record[-1] for record in discovery)
    reserve = MIN_MATCHES * (MAX_CUES + 1)
    rounds = min(ROUNDS, (SCREEN_BUDGET - reserve) // len(bank))
    broad = randomized_trials(bank, rounds, 'broad') if options else ()
    first = screen(bank, broad, center)
    favored = shortlist(options, first, floor)
    indices = (0, *(index + 1 for index in favored))
    focused = tuple(bank[index] for index in indices)
    rounds = min(ROUNDS, (SCREEN_BUDGET - len(broad)) // len(focused))
    concentrated = randomized_trials(focused, rounds, 'focused') if favored else ()
    second = screen(focused, concentrated, center)
    estimates = combined_estimates(first, second, indices, len(broad), len(concentrated)) if favored else second
    corrections = choose(tuple(options[index] for index in favored), estimates, floor)
    comparison, challenge = compare_corrections(window, reference, parent, start, corrections, seed, floor, score)
    return dict(start=start, discovery=discovery, cues=cues, options=options, wide_log=broad, first=first,
                shortlist=favored, focused_log=concentrated, estimates=estimates, corrections=corrections,
                comparison=comparison, challenge=challenge, interactions=window.spent - before)
