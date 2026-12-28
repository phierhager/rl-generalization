"""Screen the stationary and clock candidates with the ordinary protected budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import clock_pressure_transfer_external as recent
from wide_transfer import clock_pressure_transfer_shard_recovery as recovery
from wide_transfer import clock_pressure_transfer_runner as service
from wide_transfer import contextual_delay_transfer_external as contextual
from wide_transfer import protected_excitation_external as excitation
from wide_transfer.decision_switch_audit import changed_decision


clock, learner = service.clock, service.BASE_LEARNER
live, model, planning = clock.live, clock.model, clock.planning
STATIONARY, CLOCK, MATCHED = ARMS = 'stationary_fit', 'clock_fit', 'matched_return_choice'
NAMESPACE = 'disclosed-clock-candidate-disagreement'
REQUIRED_LIFT = .04
FAMILIES = {recent.tasks.REGENERATOR: recent, recent.tasks.SAMPLING: recent,
            contextual.tasks.JET: contextual, excitation.tasks.LATCH: excitation}


def screen(trials, reference, rules, seed, counts):
    actors = tuple(clock.restore(reference, trials.span - 1, item, evidence=True) for item in rules)
    schedule = [index % len(actors) for index in range(live.SCREEN)]
    if len(actors) != 2 or live.SCREEN % 2:
        raise ValueError('use an equal complete-return budget for the two frozen policies')
    Random(f'{seed}:matched-clock-choice').shuffle(schedule)
    common, unique = [], [[], []]
    for index in schedule:
        sampled = trials.sample(actors[index], 'protected_matched_clock_choice')
        if sampled is None:
            return ()
        trial, raw = sampled
        excess = raw - trials.floor
        if changed_decision(trial, actors[1 - index]):
            unique[index].append(excess)
        else:
            common.append(excess)
    estimates = [(sum(common) + 2. * sum(branch)) / len(schedule) for branch in unique]
    winner = int(all(unique) and estimates[1] - estimates[0] >= REQUIRED_LIFT * (1. - trials.floor))
    counts['screens'] += 1
    counts['disagreements'] += sum(map(len, unique))
    if estimates[winner] < live.slot.MIN_GAIN * (1. - trials.floor):
        return ()
    counts['clock_nominations'] += winner
    return rules[winner]


def nominate(trials, reference, capability, seed, stats, *, allow_context_delay, directed, context_evidence,
             planning_stats, method, counts):
    if method != clock.SHORT:
        raise ValueError('the matched screen compares stationary fitting with the four-step clock candidate')
    length = clock.FIT + clock.CHOOSE + clock.VERIFY + clock.HOLDOUT
    reserve = (learner.RETURNS + live.SCREEN + live.slot.RESERVE) * trials.span
    probes = length * min(trials.span, learner.PULSE_STEPS + 2)
    if not trials.clean or trials.deadline - trials.world.spent < reserve + probes:
        return ()
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    scout = live.DeadlineController(learner.Pulse(commands, reference.fallback, f'{seed}:contextual-delay-scout'))
    stats['fit_trials'] += 1
    samples = trials.gather(scout, length, 'contextual_delay_training_probes')
    if len(samples) != length:
        return ()
    histories = clock.record_delay_samples(samples)
    cutoff = clock.FIT + clock.CHOOSE
    training = histories[:clock.FIT]
    selected = histories[clock.FIT:cutoff]
    checked = histories[cutoff:cutoff + clock.VERIFY]
    validation = histories[cutoff + clock.VERIFY:]
    _, global_model, local_model = model.select(training, selected, checked)
    local = allow_context_delay and local_model[-1]
    delays, rows, _, supported = local_model if local else global_model
    if not supported:
        return ()
    stats['delay_checks'] += 1
    context_evidence['checked_context'] += local
    returns = learner.return_trials(trials, reference, commands, delays, rows, seed, directed and local)
    if len(returns) != learner.RETURNS:
        return ()
    policy, transitions = model.reward_policy(commands, delays, rows, returns)
    delays_sorted, transitions_sorted = tuple(sorted(delays.items())), tuple(sorted(transitions.items()))
    stationary = (((learner.TAG, True, (delays_sorted, tuple(sorted(policy.items())), transitions_sorted)), ()),)
    horizon = max(len(pressed) for _, pressed, _ in returns)
    if horizon < 4:
        actor = clock.restore(reference, trials.span - 1, stationary, evidence=True)
        checked = trials.gather(actor, live.SCREEN, 'independent_contextual_return_screen')
        selected = ()
        if len(checked) == live.SCREEN and mean(value for _, value in checked) - trials.floor >= live.slot.MIN_GAIN * (1. - trials.floor):
            selected = stationary
    else:
        spec = model.reward.ReturnDesign(commands, transitions)
        basis = planning.clock.temporal_features(horizon)['clock_harmonics']
        words, _, credits = recovery.clock_credits(spec, rows, basis @ planning.clock.fit(returns, spec, delays, basis))
        transition, _, metrics = planning.checked_kernels(training, validation, delays, spec, words)
        planning_stats['factor_checks'] += 1
        planning_stats['factor_alignments'] += metrics['aligned']
        program = next(table for depth, table in planning.lookahead.planning_tables(transition, credits) if depth == 4)
        fields = (clock.FORMAT, delays_sorted, transitions_sorted, tuple(sorted(words.items())), commands,
                  tuple(map(tuple, program.tolist())))
        timed = (((learner.TAG, True, fields), ()),)
        selected = screen(trials, reference, (stationary, timed), seed, counts)
    if selected:
        stats['nominations'] += 1
        context_evidence['context_nominations'] += local
    return selected


def evaluate(identity):
    family, law, draw = identity
    design = FAMILIES[family]
    shared = None
    results = []
    for arm in ARMS:
        counts = dict(screens=0, disagreements=0, clock_nominations=0)
        learned = partial(nominate, counts=counts) if arm == MATCHED else clock.learn
        method = service.MATCHED if arm == STATIONARY else service.PRIMARY
        with patch.object(clock, 'learn', learned), recovery.repaired_evaluation():
            row, _ = service.run(design, identity, NAMESPACE, method)
        trace, = row.pop('arms').values()
        if shared is not None and row != shared:
            raise ValueError('the three matched proposals must share world draws and clocks')
        shared = row
        results.append(dict(family=family, law=law, draw=draw, arm=arm, **counts,
                            **{phase: trace['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')},
                            cumulative=trace['cumulative_gain'], exposed=trace['exposed'], raw=trace['any_raw_loss'],
                            paid=trace['paid_loss'], scope=trace['scope_failure']))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', default=2275300, type=int)
    cli.add_argument('--draws', default=16, type=int)
    cli.add_argument('--workers', default=2, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    roster = ((family, law, draw) for family, draw in product(FAMILIES, range(args.first_draw, args.first_draw + args.draws))
              for law in FAMILIES[family].regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
