"""Measure checked planning through live admission and arbitrary-time repair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_factorized_transition_development as planning
from wide_transfer import contextual_delay_live_development as contextual


live, model, feedback = contextual.live, contextual.model, contextual.feedback
disclosed = planning.disclosed
REFERENCE, SHORT, PRIMARY = ARMS = 'matched_contextual_return', 'clock_four_step', 'checked_factorized_planning'
GREEDY = 'clock_one_step'
FORMAT = 'checked_clock_plan'
NAMESPACE = 'disclosed-checked-factorized-planning'
BASE_RESTORE = contextual.restore
FIT, CHOOSE, VERIFY, HOLDOUT = 20, 8, 6, 6


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, fields = rules[0][0]
    if tag != contextual.TAG or fields[0] != FORMAT:
        return BASE_RESTORE(reference, horizon, rules, evidence=evidence)
    _, delays, transitions, words, commands, program = fields
    spec = SimpleNamespace(commands=commands, dynamics=dict(transitions))
    return live.DeadlineController(planning.Operator(reference.fallback, dict(delays), spec,
                                                     dict(words), np.asarray(program, dtype=int)))


def record_delay_samples(samples):
    records = []
    for trial, _ in samples:
        words, commands = feedback.evidence.words_and_commands(trial)
        pressed = commands[:contextual.PULSE_STEPS]
        records.append((words[:len(pressed) + 1], pressed, 0.))
    return records


def learn(trials, reference, capability, seed, stats, *, allow_context_delay, directed, context_evidence,
          method, planning_stats):
    short = FIT + CHOOSE + VERIFY + HOLDOUT
    reserve = (contextual.RETURNS + live.SCREEN + live.slot.RESERVE) * trials.span
    probes = short * min(trials.span, contextual.PULSE_STEPS + 2)
    if not trials.clean or trials.deadline - trials.world.spent < reserve + probes:
        return ()
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    scout = live.DeadlineController(contextual.Pulse(commands, reference.fallback, f'{seed}:contextual-delay-scout'))
    stats['fit_trials'] += 1
    samples = trials.gather(scout, short, 'contextual_delay_training_probes')
    if len(samples) != short:
        return ()
    records = record_delay_samples(samples)
    training = records[:FIT]
    selection = records[FIT:FIT + CHOOSE]
    checked = records[FIT + CHOOSE:FIT + CHOOSE + VERIFY]
    validation = records[FIT + CHOOSE + VERIFY:]
    _, global_model, local_model = model.select(training, selection, checked)
    use_local = allow_context_delay and local_model[-1]
    delays, counts, _, validated = local_model if use_local else global_model
    if not validated:
        return ()
    stats['delay_checks'] += 1
    context_evidence['checked_context'] += use_local
    returns = contextual.return_trials(trials, reference, commands, delays, counts, seed, directed and use_local)
    if len(returns) != contextual.RETURNS:
        return ()
    policy, transitions = model.reward_policy(commands, delays, counts, returns)
    fields = tuple(sorted(delays.items())), tuple(sorted(policy.items())), tuple(sorted(transitions.items()))
    pooled = None
    if method != REFERENCE:
        horizon = max(len(pressed) for _, pressed, _ in returns)
        if horizon >= 4:
            spec = model.reward.ReturnDesign(commands, transitions)
            basis = planning.clock.temporal_features(horizon)['clock_harmonics']
            words, _, credits = planning.lookahead.forecast(spec, counts, basis @ planning.clock.fit(returns, spec, delays, basis))
            empirical, checked_pool, metrics = planning.checked_kernels(training, validation, delays, spec, words)
            pooled = checked_pool if method == PRIMARY else None
            planning_stats['factor_checks'] += 1
            planning_stats['factor_alignments'] += metrics['aligned']
            planning_stats['factor_accepts'] += pooled is not None
            depth = 1 if method == GREEDY else 4
            dynamics, depth = (pooled, horizon) if pooled is not None else (empirical, depth)
            table = next(table for length, table in planning.lookahead.planning_tables(dynamics, credits) if length == depth)
            fields = (FORMAT, tuple(sorted(delays.items())), tuple(sorted(transitions.items())),
                      tuple(sorted(words.items())), commands, tuple(map(tuple, table.tolist())))
    rules = (((contextual.TAG, True, fields), ()),)
    actor = restore(reference, trials.span - 1, rules, evidence=True)
    fresh = trials.gather(actor, live.SCREEN, 'independent_contextual_return_screen')
    if len(fresh) == live.SCREEN and mean(value for _, value in fresh) - trials.floor >= live.slot.MIN_GAIN * (1. - trials.floor):
        stats['nominations'] += 1
        context_evidence['context_nominations'] += use_local
        planning_stats['factor_nominations'] += pooled is not None
        return rules
    return ()


def compare(identity, *, arms=ARMS):
    family, law, draw = identity
    shared = None
    for method in arms:
        metrics = dict(factor_checks=0, factor_alignments=0, factor_accepts=0, factor_nominations=0)
        learner = partial(learn, method=method, planning_stats=metrics)
        with (patch.multiple(contextual, restore=restore, learn=learner),
              disclosed.study.previous.recovery.checked_recovery(watch_commands=True,
                                                                  repair_frame=True, repair_commands=True)):
            record, trace = contextual.operate(disclosed, identity, NAMESPACE, contextual.DIRECTIONAL)
        outcome, = record.pop('arms').values()
        if shared is not None and record != shared:
            raise ValueError('pair every test at the same held-out service clocks')
        shared = record
        clocks = outcome['scores']
        yield dict(family=family, law=law, draw=draw, arm=method, **trace, **metrics,
                   **{phase: clocks[phase]['gain'] for phase in ('early', 'sampled', 'final')},
                   cumulative=outcome['cumulative_gain'], final_active=clocks['final']['active'],
                   raw=outcome['any_raw_loss'], paid=outcome['paid_loss'], scope=outcome['scope_failure'])


def evaluate(identity, *, arms=ARMS):
    return list(compare(identity, arms=arms))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=12, type=int)
    cli.add_argument('--include-one-step', action='store_true')
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    roster = ((family, law, draw) for family, draw in product(planning.clock.FAMILIES,
              range(args.first_draw, args.first_draw + args.draws)) for law in disclosed.regimes(family))
    arms = (*ARMS, GREEDY) if args.include_one_step else ARMS
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(partial(evaluate, arms=arms), roster) for row in group])
