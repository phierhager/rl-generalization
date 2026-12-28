"""Compare variable-count complete programs through protected live admission."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import censored_portfolio_development as portfolio
from wide_transfer import variable_length_program_development as variable
from wide_transfer import variable_program_quotient_repair as quotient
from wide_transfer.envelope_learner import DeadlineController


REFERENCE, SHORT, FULL = ARMS = 'frozen_window_portfolio', 'variable_program_48', 'variable_program_96'
ADAPTIVE = 'variable_program_available_budget'
REBIND = 'variable_program_quotient_rebind'
FITTING = {SHORT: 48, FULL: 96, ADAPTIVE: 96, REBIND: 96}
NAMESPACE = 'disclosed-live-variable-number-of-events'
TAG = 'checked_complete_variable_event_program'
combined = portfolio.timing.portfolio
existing = combined.events.reconsider
base_restore = combined.restore
base_window_fit = portfolio.archive.BASE_RECONSIDER
window_fallback = portfolio.timing.BASE_COLLECT
slot = combined.slot
QUOTIENT_PREVIEW, QUOTIENT_SCREEN = 8, 4


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == TAG:
        _, _, (maximum, contexts) = rules[0][0]
        return DeadlineController(variable.VariableEvents(reference, maximum, None, dict(contexts)))
    return base_restore(reference, horizon, rules, evidence=evidence)


def nominate(trials, reference, capability, seed, passive, budget, adjustable, counts):
    if passive is None or not trials.clean:
        return ()
    paths, default = passive
    sizes = tuple(variable.complete_count(words) for words in paths)
    if 0 in sizes or len(set(sizes)) == 1 and max(sizes) <= 8:
        return ()
    commands = tuple(sorted(set(capability.allowed_commands) - set(default.ravel()) - {reference.fallback}))
    if len(commands) != 3:
        return ()
    counts['variable_signature'] += 1
    available = trials.available() - slot.SCREEN - slot.RESERVE
    planned = min(budget, available) if adjustable else budget
    if planned < FITTING[SHORT] or planned > available:
        counts['budget_declines'] += 1
        return ()
    maximum = max(sizes)
    programs, covered = variable.variable_programs(trials, reference, maximum, commands, seed, planned)
    counts['complete_trials'] += covered
    if not programs or covered != planned:
        return ()
    rules = (((TAG, True, (maximum, tuple(sorted(programs.items())))), ()),)
    policy = restore(reference, trials.span - 1, rules)
    screen = trials.gather(policy, slot.SCREEN, 'independent_variable_count_return')
    if len(screen) == slot.SCREEN and mean(raw for _, raw in screen) - trials.floor >= slot.MIN_GAIN * (1 - trials.floor):
        counts['nominations'] += 1
        return rules
    return ()


def rebind_archive(trials, reference, archive, counts):
    if not trials.clean or trials.available() < QUOTIENT_PREVIEW + QUOTIENT_SCREEN + slot.RESERVE:
        return ()
    rules, previous_gain = archive
    _, _, (maximum, archive_items) = rules[0][0]
    preview = slot.baseline.pure.probe.gather(trials, reference, QUOTIENT_PREVIEW, 'variable_event_quotient_reference')
    counts['rebind_trials'] += 1
    if preview is None or any(not variable.complete_count(path) for path in preview[0]):
        return ()
    public = tuple(quotient.prior.canonical(path) for path in preview[0])
    rebound, _ = quotient.projected_programs(dict(archive_items), public)
    if len(rebound) < .75 * len(archive_items):
        return ()
    proposed = (((TAG, True, (maximum, tuple(sorted(rebound.items())))), ()),)
    actor = restore(reference, trials.span - 1, proposed)
    proof = trials.gather(actor, QUOTIENT_SCREEN, 'independent_quotient_return')
    threshold = max(slot.MIN_GAIN * (1 - trials.floor), slot.RETAINED * previous_gain)
    if len(proof) == QUOTIENT_SCREEN and mean(raw for _, raw in proof) - trials.floor >= threshold:
        counts['rebinds'] += 1
        return proposed
    return ()


def reconsider(next_route, trials, reference, capability, seed, archive, *, captured, budget, adjustable,
               rebind, variable_counts, **options):
    owns = bool(archive and archive[0][0][0][0] == TAG)
    if archive and not owns:
        return next_route(trials, reference, capability, seed, archive, **options)
    start = trials.world.spent
    try:
        if owns:
            rules, gain = archive
            if trials.available() >= slot.ARCHIVE + slot.RESERVE:
                actor = restore(reference, trials.span - 1, rules)
                checked = trials.gather(actor, slot.ARCHIVE, 'variable_count_archive_confirmation')
                if len(checked) == slot.ARCHIVE and mean(raw for _, raw in checked) - trials.floor >= slot.RETAINED * gain:
                    variable_counts['rechecked'] += 1
                    return rules, 'policy_rechecked'
            if rebind:
                retargeted = rebind_archive(trials, reference, archive, variable_counts)
                if retargeted:
                    return retargeted, 'variable_event_quotient_rebound'
            if not trials.clean:
                return (), 'unverified_variable_count_archive'
        passive = captured.get(trials, {}).get('baseline')
        minimum = FITTING[SHORT] if adjustable else budget
        if passive is None and owns and trials.available() >= slot.PASSIVE + minimum + slot.SCREEN + slot.RESERVE:
            passive = slot.baseline.pure.probe.gather(trials, reference, slot.PASSIVE, 'variable_count_archive_preview')
        proposal = nominate(trials, reference, capability, seed, passive, budget, adjustable, variable_counts)
        if proposal or not trials.clean:
            return proposal, 'variable_count_candidate' if proposal else 'unverified_variable_count_candidate'
    finally:
        variable_counts['charge'] += trials.world.spent - start
    return next_route(trials, reference, capability, seed, None, **options)


def integrate(next_route, trials, reference, capability, seed, archive, *, captured, stats,
              variable_counts, budget, adjustable, rebind, **options):
    additional = partial(reconsider, next_route, captured=captured, budget=budget, adjustable=adjustable,
                         rebind=rebind, variable_counts=variable_counts)
    return existing(additional, trials, reference, capability, seed, archive, captured=captured, stats=stats, **options)


def extend_windows(trials, reference, capability, seed, archive, *, captured, variable_counts, budget, adjustable,
                   rebind, **options):
    additional = partial(reconsider, window_fallback, captured=captured, budget=budget, adjustable=adjustable,
                         rebind=rebind, variable_counts=variable_counts)
    with patch.object(portfolio.timing, 'BASE_COLLECT', additional):
        return base_window_fit(trials, reference, capability, seed, archive, captured=captured, **options)


def run(design, identity, arm, namespace=NAMESPACE, *, after_windows=False):
    counts = dict(variable_signature=0, complete_trials=0, budget_declines=0, nominations=0, rechecked=0, charge=0)
    if arm == REFERENCE:
        return portfolio.run(design, identity, portfolio.REBIND, namespace), counts
    if arm == REBIND:
        counts.update(rebind_trials=0, rebinds=0)
    options = dict(variable_counts=counts, budget=FITTING[arm], adjustable=arm in (ADAPTIVE, REBIND), rebind=arm == REBIND)
    extension = (patch.object(portfolio.archive, 'BASE_RECONSIDER', partial(extend_windows, **options)) if after_windows
                 else patch.object(combined.events, 'reconsider', partial(integrate, **options)))
    routes = (*combined.baseline.prior.DECLARED_ROUTES, TAG)
    with (patch.object(portfolio.timing, 'BASE_RESTORE', restore), extension,
          patch.object(combined.baseline.prior, 'DECLARED_ROUTES', routes)):
        return portfolio.run(design, identity, portfolio.REBIND, namespace), counts


def compare(identity, arms=ARMS, *, after_windows=False):
    family, law, draw = identity
    design = variable.PANELS.get(family, variable.events_panel)
    results, shared, baseline = [], None, None
    for arm in arms:
        record, counts = run(design, identity, arm, after_windows=after_windows)
        trace, = record.pop('arms').values()
        if shared is None:
            shared, baseline = record, trace
        elif shared != record:
            raise ValueError('compare the same world and edit clocks across variable-count proposals')
        row = dict(family=family, law=law, draw=draw, arm=arm, same=trace == baseline, **counts)
        if trace.get('refused'):
            results.append(dict(row, refused=True, spent=trace['spent']))
            continue
        clocks = trace['scores']
        trials = [t for t in trace['trials'] if t['approval'] and t['route'] == TAG]
        repairs = [t['finish'] - record['switch'] for t in trials if t['start'] >= record['switch']]
        results.append(dict(row, refused=False, early=clocks['early']['gain'], final=clocks['final']['gain'],
                            cumulative=trace['cumulative_gain'], active=clocks['final']['active'],
                            approvals=len(trials), repair=min(repairs, default=None), raw=trace['any_raw_loss'],
                            paid=trace['paid_loss'], scope=trace['scope_failure']))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--families', nargs='+', default=(variable.cutting_panel.tasks.CUTTING,
                                                      variable.cutting_panel.tasks.CAPSTAN,
                                                      variable.events_panel.tasks.BRACING,
                                                      variable.events_panel.REFUSAL))
    cli.add_argument('--output', type=Path, required=True)
    variant = cli.add_mutually_exclusive_group()
    variant.add_argument('--adaptive', action='store_true')
    variant.add_argument('--rebind', action='store_true')
    cli.add_argument('--after-windows', action='store_true')
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(args.families, range(args.first_draw, args.first_draw + args.draws))
             for law in variable.PANELS.get(family, variable.events_panel).regimes(family))
    arms = ARMS
    if args.adaptive:
        arms = REFERENCE, SHORT, ADAPTIVE
    if args.rebind:
        arms = REFERENCE, ADAPTIVE, REBIND
    with ProcessPoolExecutor(max_workers=4) as pool:
        evaluate = partial(compare, arms=arms, after_windows=args.after_windows)
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
