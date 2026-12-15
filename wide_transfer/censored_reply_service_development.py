"""Test censored replies through the existing live admission and repair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import censored_reply_binding_development as reader
from wide_transfer import complete_and_contextual_portfolio as portfolio
from wide_transfer.envelope_learner import DeadlineController


REFERENCE = 'existing_portfolio'
ARMS = (REFERENCE, *reader.ARMS)
TAG = 'checked_completed_censored_reply'
NAMESPACE = 'disclosed-live-completed-censored-replies'
FIT, SCREEN, RETAIN = 24, 6, 6
MIN_GAIN, RETAINED = .10, .80
BASE_RESTORE, BASE_FALLBACK = portfolio.restore, portfolio.fallback
BASE_COLLECT = portfolio.contextual.BASE_COLLECT
RESERVE = portfolio.contextual.RESERVE


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] != TAG:
        return BASE_RESTORE(reference, horizon, rules, evidence=evidence)
    _, _, (frame, commands, layout) = rules[0][0]
    return DeadlineController(reader.Reader(reference, frame, commands, layout=layout))


def candidate(trials, reference, capability, seed, passive, arm, counts):
    required = reader.SURVEY + 3 * reader.OMISSIONS + FIT + SCREEN + RESERVE
    if passive is None or trials.available() < required or not trials.clean:
        return ()
    frame = reader.prior.prior.cadence.boundaries(passive[0])
    commands = reader.commands_from(passive, reference, capability)
    if frame is None or len(commands) != 3:
        return ()
    counts['frame'] += 1
    sources = reader.verify_sources(trials, reference, frame, commands)
    if not sources or not trials.clean:
        return ()
    counts['sources'] += len(sources)
    for _, complete, options in reader.fitting_data(trials, reference, frame, commands, sources, seed, (FIT,), (arm,)):
        counts['fit'] += complete
        if arm not in options:
            return ()
        counts['offers'] += 1
        start, request, passive_words = frame
        frozen_frame = start, request, tuple(sorted(passive_words))
        rules = (((TAG, True, (frozen_frame, commands, options[arm])), ()),)
        actor = restore(reference, trials.span - 1, rules)
        outcomes = trials.gather(actor, SCREEN, 'independent_censored_reply_return')
        if len(outcomes) == SCREEN and mean(value for _, value in outcomes) - trials.floor >= MIN_GAIN * (1 - trials.floor):
            counts['nominations'] += 1
            return rules
    return ()


def reconsider(trials, reference, capability, seed, archive, *, captured, censored_arm, censored_counts, **options):
    owned = bool(archive and archive[0][0][0][0] == TAG)
    if archive and not owned:
        return BASE_COLLECT(trials, reference, capability, seed, archive, **options)
    start = trials.world.spent
    try:
        if owned:
            rules, old_gain = archive
            if trials.available() >= RETAIN + RESERVE:
                actor = restore(reference, trials.span - 1, rules)
                outcomes = trials.gather(actor, RETAIN, 'censored_reply_archive_return')
                if len(outcomes) == RETAIN and mean(value for _, value in outcomes) - trials.floor >= RETAINED * old_gain:
                    censored_counts['archive'] += 1
                    return rules, 'policy_rechecked'
            if not trials.clean:
                return (), 'unverified_censored_reply_archive'
        passive = captured.get(trials, {}).get('baseline')
        if passive is None and owned:
            needed = reader.PASSIVE + reader.SURVEY + 3 * reader.OMISSIONS + FIT + SCREEN + RESERVE
            if trials.available() >= needed:
                passive = reader.prior.prior.probe.gather(trials, reference, reader.PASSIVE, 'censored_reply_archive_reference')
        policy = candidate(trials, reference, capability, seed, passive, censored_arm, censored_counts)
        if policy or not trials.clean:
            return policy, 'censored_reply_candidate' if policy else 'unverified_censored_reply_evidence'
    finally:
        censored_counts['charge'] += trials.world.spent - start
    return BASE_COLLECT(trials, reference, capability, seed, None, **options)


def fallback(trials, reference, capability, seed, archive, *, captured, censored_arm, censored_counts, **options):
    handler = partial(reconsider, captured=captured, censored_arm=censored_arm, censored_counts=censored_counts)
    with patch.object(portfolio.contextual, 'BASE_COLLECT', handler):
        return BASE_FALLBACK(trials, reference, capability, seed, archive, captured=captured, **options)


def run(design, identity, arm, *, portfolio_arm=portfolio.FRESH, namespace=NAMESPACE):
    counts = dict(frame=0, sources=0, fit=0, offers=0, nominations=0, archive=0, charge=0)
    if arm == REFERENCE:
        return portfolio.run(design, identity, portfolio_arm, namespace), counts
    routes = (*portfolio.baseline.prior.DECLARED_ROUTES, TAG)
    adapted = partial(fallback, censored_arm=arm, censored_counts=counts)
    with (patch.multiple(portfolio, restore=restore, fallback=adapted),
          patch.object(portfolio.baseline.prior, 'DECLARED_ROUTES', routes)):
        return portfolio.run(design, identity, portfolio_arm, namespace), counts


def compare(identity):
    family, law, draw = identity
    results, common = [], None
    for arm in ARMS:
        outcome, counts = run(portfolio.PANELS[family], identity, arm)
        trace, = outcome.pop('arms').values()
        if common is not None and outcome != common:
            raise ValueError('use matched environment laws and clocks across censored reply arms')
        common = outcome
        row = dict(family=family, law=law, draw=draw, arm=arm, **counts)
        if trace.get('refused'):
            results.append(dict(row, refused=True, spent=trace['spent']))
            continue
        approvals = [attempt for attempt in trace['trials'] if attempt['approval'] and attempt['route'] == TAG]
        repairs = [attempt['finish'] - common['switch'] for attempt in approvals if attempt['start'] >= common['switch']]
        alarms = [clock - common['switch'] for clock, _ in trace['alarms'] if clock >= common['switch']]
        results.append(dict(row, refused=False, raw=trace['any_raw_loss'], paid=trace['paid_loss'],
                            scope=trace['scope_failure'], active=trace['scores']['final']['active'],
                            early=trace['scores']['early']['gain'], sampled=trace['scores']['sampled']['gain'],
                            final=trace['scores']['final']['gain'], cumulative=trace['cumulative_gain'],
                            first_alarm=min(alarms, default=None), repaired=min(repairs, default=None),
                            audit=mean(t['audit_charge'] for t in approvals) if approvals else None,
                            approvals=len(approvals)))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--families', nargs='+', default=(reader.disclosed.tasks.CENSORED, reader.prior.parity.tasks.REPORTS,
                                                        reader.disclosed.tasks.REFUSAL))
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(args.families, range(args.first_draw, args.first_draw + args.draws))
             for law in portfolio.PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
