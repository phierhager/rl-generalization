"""Test a verified context-dependent delay through live admission and repair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import contextual_delay_model_development as model
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.panel import REGIMES


excitation, feedback, live = model.excitation, model.feedback, model.live
TAG = 'checked_context_dependent_delay'
NAMESPACE = 'disclosed-contextual-delay-in-service'
ARMS = 'global_delay_only', 'locally_checked_delay'
DIRECTIONAL = 'locally_checked_directional_returns'
FIT, SELECT, VERIFY, RETURNS, PULSE_STEPS = 20, 10, 10, 20, 64
BASE_RESTORE, BASE_RECONSIDER = live.restore, live.reconsider


class Pulse(excitation.Scout):
    def action(self, age, remaining, abort=False):
        return self.fallback if abort or age >= PULSE_STEPS else self.random.choice(self.commands)


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, fields = rules[0][0]
    if tag != TAG:
        return BASE_RESTORE(reference, horizon, rules, evidence=evidence)
    delays, policy, dynamics = map(dict, fields)
    return DeadlineController(model.Actor(reference.fallback, delays, policy, dynamics))


def return_trials(trials, reference, commands, delays, table, seed, directed):
    random = DeadlineController(feedback.Uniform(commands, reference.fallback, f'{seed}:contextual-return-fit'))
    dynamics = {key: feedback.modal(counts) for key, counts in table.items()}
    spec = model.ContextDesign(commands, dynamics)
    policies = model.reward.policy_bank(spec, seed) if directed else ()
    forecasts = np.array([spec.forecast(policy, trials.span - 1) for policy in policies])
    returns = []
    for index in range(RETURNS):
        actor = random
        if policies and index % 4:
            selected = int(np.argmax(spec.information(forecasts)))
            actor = DeadlineController(model.Actor(reference.fallback, delays, policies[selected], dynamics))
        observed = trials.sample(actor, 'contextual_delay_terminal_returns')
        if observed is None:
            return ()
        path, raw = observed
        words, pressed = feedback.evidence.words_and_commands(path, include_terminal=True)
        returns.append((words, pressed, raw - trials.floor))
        if policies:
            spec.record(words, pressed, delays)
    return returns


def learn(trials, reference, capability, seed, stats, *, allow_context_delay, directed, context_evidence):
    short = FIT + SELECT + VERIFY
    reserve = (RETURNS + live.SCREEN + live.slot.RESERVE) * trials.span
    probes = short * min(trials.span, PULSE_STEPS + 2)
    if not trials.clean or trials.deadline - trials.world.spent < reserve + probes:
        return ()
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    scout = DeadlineController(Pulse(commands, reference.fallback, f'{seed}:contextual-delay-scout'))
    stats['fit_trials'] += 1
    samples = trials.gather(scout, short, 'contextual_delay_training_probes')
    if len(samples) != short:
        return ()
    records = [(*feedback.evidence.words_and_commands(path), raw - trials.floor) for path, raw in samples]
    fit, select = records[:FIT], records[FIT:FIT + SELECT]
    _, global_model, improved = model.select(fit, select, records[FIT + SELECT:])
    use_local = allow_context_delay and improved[-1]
    delays, table, _, validated = improved if use_local else global_model
    if not validated:
        return ()
    stats['delay_checks'] += 1
    context_evidence['checked_context'] += use_local
    returns = return_trials(trials, reference, commands, delays, table, seed, directed and use_local)
    if len(returns) != RETURNS:
        return ()
    policy, dynamics = model.reward_policy(commands, delays, table, returns)
    fields = tuple(sorted(delays.items())), tuple(sorted(policy.items())), tuple(sorted(dynamics.items()))
    rules = (((TAG, True, fields), ()),)
    operator = restore(reference, trials.span - 1, rules, evidence=True)
    checked = trials.gather(operator, live.SCREEN, 'independent_contextual_return_screen')
    if len(checked) == live.SCREEN and mean(raw for _, raw in checked) - trials.floor >= live.slot.MIN_GAIN * (1. - trials.floor):
        stats['nominations'] += 1
        context_evidence['context_nominations'] += use_local
        return rules
    return ()


def reconsider(trials, reference, capability, seed, archive, *, captured, stats, allow_context_delay, directed,
               context_evidence, **options):
    owns = bool(archive and archive[0][0][0][0] == TAG)
    if archive and not owns:
        return BASE_RECONSIDER(trials, reference, capability, seed, archive, captured=captured, stats=stats, **options)
    start = trials.world.spent
    try:
        if owns and trials.available() >= live.slot.ARCHIVE + live.slot.RESERVE:
            rules, gain = archive
            operator = restore(reference, trials.span - 1, rules, evidence=True)
            checked = trials.gather(operator, live.slot.ARCHIVE, 'contextual_delays_archive_screen')
            if len(checked) == live.slot.ARCHIVE and mean(raw for _, raw in checked) - trials.floor >= live.slot.RETAINED * gain:
                stats['archive_rechecks'] += 1
                return rules, 'contextual_delay_rechecked'
        passive = captured.get(trials, {}).get('baseline')
        if owns or excitation.compact(passive):
            rules = learn(trials, reference, capability, seed, stats, allow_context_delay=allow_context_delay, directed=directed,
                          context_evidence=context_evidence)
            if rules or not trials.clean:
                return rules, 'verified_contextual_delay' if rules else 'unverified_contextual_delay'
    finally:
        stats['charge'] += trials.world.spent - start
    return live.BASE_FALLBACK(trials, reference, capability, seed, None, **options)


def operate(design, identity, namespace, arm):
    prior = live.portfolio.combined.baseline.prior
    context_evidence = dict(checked_context=0, context_nominations=0)
    route = partial(reconsider, allow_context_delay=arm != ARMS[0], directed=arm == DIRECTIONAL,
                    context_evidence=context_evidence)
    with (patch.multiple(live, restore=restore, reconsider=route),
          patch.object(prior, 'DECLARED_ROUTES', (*prior.DECLARED_ROUTES, TAG))):
        result, stats = live.run(design, identity, live.PRIMARY, namespace)
    return result, dict(**stats, **context_evidence)


def compare(identity, *, trial_design=False):
    cohort, law, draw = identity
    design = model.make_design(cohort)
    rows, shared = [], None
    arms = (*ARMS, DIRECTIONAL) if trial_design else ARMS
    for arm in arms:
        result, stats = operate(design, (model.FAMILY, law, draw), f'{NAMESPACE}:{cohort}', arm)
        trace, = result.pop('arms').values()
        if shared is not None and shared != result:
            raise ValueError('pair all live contexts and clocks within the contrast')
        shared = result
        edit, clocks = result['switch'], trace['scores']
        repaired = [item['finish'] - edit for item in trace['trials']
                    if item['approval'] and item['route'] == TAG and item['start'] >= edit]
        final = live.slot.routes.active_route(dict(result, arms={arm: trace}), arm, 'final')
        rows.append(dict(cohort=cohort, law=law, draw=draw, arm=arm, **stats,
                         early=clocks['early']['gain'], final=clocks['final']['gain'],
                         repaired=min(repaired, default=None), active=clocks['final']['active'],
                         delay_final=final == TAG,
                         raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--compare-return-designs', action='store_true')
    args = cli.parse_args()
    roster = product(model.TYPES, (*REGIMES, 'aliased', 'misdirected'), range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        check = partial(compare, trial_design=args.compare_return_designs)
        write_csv(args.output, [row for group in pool.map(check, roster) for row in group])
