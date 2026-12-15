"""Nominate an archived policy from the fresh learner's ordinary training pulses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import clock_archive_transport_development as archive_fit


service, learner, live = archive_fit.service, archive_fit.learner, archive_fit.live
clock, feedback = archive_fit.clock, archive_fit.feedback
REFERENCE, SHARED = ARMS = 'fresh_clock_fit', 'shared_pulse_archive_fit'
FAMILIES = {**archive_fit.FAMILIES, archive_fit.recent.tasks.PIGMENT: archive_fit.recent}
NAMESPACE = 'disclosed-shared-clock-archive-fit'


def learn(fresh_fit, archive, counts, trials, reference, capability, seed, stats, **options):
    collect_returns = learner.return_trials
    nomination = ()
    context = options['context_evidence']
    previous_checks = context['checked_context']

    def returns(trials, reference, commands, delays, rows, seed, directed):
        nonlocal nomination
        counts['transport_attempts'] += 1
        transitions = {key: feedback.modal(masses) for key, masses in rows.items()}
        programs = archive_fit.rules_for(archive[0], delays, transitions, commands)
        counts['compatible_draws'] += bool(programs)
        crossover = len(programs) * archive_fit.REPEATS if len(programs) > 1 else 0
        reserve = learner.RETURNS + 2 * live.SCREEN + live.slot.RESERVE + crossover
        if programs and trials.available() >= reserve:
            start = trials.world.spent
            nomination = archive_fit.check_programs(trials, reference, seed, programs, archive[1], counts)
            counts['transport_charge'] += trials.world.spent - start
            if nomination or not trials.clean:
                return ()
        return collect_returns(trials, reference, commands, delays, rows, seed, directed)

    with patch.object(learner, 'return_trials', returns):
        fitted = fresh_fit(trials, reference, capability, seed, stats, **options)
    if nomination:
        stats['nominations'] += 1
        context['context_nominations'] += context['checked_context'] > previous_checks
        return nomination
    return fitted


def reconsider(trials, reference, capability, seed, archive, *, archive_stats, **options):
    if not archive or archive[0][0][0][0] != learner.TAG or archive[0][0][0][2][0] != clock.FORMAT:
        return archive_fit.BASE_RECONSIDER(trials, reference, capability, seed, archive, **options)
    with patch.object(learner, 'learn', partial(learn, learner.learn, archive, archive_stats)):
        return archive_fit.BASE_RECONSIDER(trials, reference, capability, seed, archive, **options)


def evaluate(identity):
    family, law, draw = identity
    design = FAMILIES[family]
    shared = None
    records = []
    for arm in ARMS:
        counts = dict(transport_attempts=0, compatible_draws=0, compatible_transports=0,
                      transport_nominations=0, transport_charge=0)
        repair = partial(reconsider, archive_stats=counts) if arm == SHARED else archive_fit.BASE_RECONSIDER
        with patch.object(learner, 'reconsider', repair):
            result, _ = service.run(design, identity, NAMESPACE, service.PRIMARY)
        trace, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('the archive arms must face matched interventions and checkpoints')
        shared = result
        records.append(dict(family=family, law=law, draw=draw, arm=arm, **counts,
                            **{phase: trace['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')},
                            cumulative=trace['cumulative_gain'], active=trace['scores']['final']['active'],
                            raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure']))
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', default=2272600, type=int)
    cli.add_argument('--draws', default=16, type=int)
    cli.add_argument('--workers', default=2, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    roster = ((family, law, draw) for family, draw in product(FAMILIES, range(args.first_draw, args.first_draw + args.draws))
              for law in FAMILIES[family].regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(evaluate, roster) for row in batch])
