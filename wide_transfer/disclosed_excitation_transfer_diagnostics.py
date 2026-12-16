"""Apply the existing contextual learner on fresh draws after external disclosure."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import contextual_delay_live_development as contextual
from wide_transfer import protected_excitation_external as disclosed


study = disclosed.study
NAMESPACE = 'disclosed-transport-of-contextual-delay'
ARMS = study.proposals.ACTIVE, *contextual.ARMS, contextual.DIRECTIONAL


def evaluate(identity):
    family, law, draw = identity
    outcomes, shared = [], None
    for arm in ARMS:
        if arm == ARMS[0]:
            result, telemetry = study.proposals.run(disclosed, identity, arm, NAMESPACE)
        else:
            with study.previous.recovery.checked_recovery(watch_commands=True, repair_frame=True, repair_commands=True):
                result, telemetry = contextual.operate(disclosed, identity, NAMESPACE, arm)
        trace, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('pair context checks on the same now-disclosed worlds and edit clocks')
        shared = result
        clocks = trace['scores']
        active = contextual.live.slot.routes.active_route(dict(result, arms={arm: trace}), arm, 'final')
        is_delay = active in (contextual.TAG, contextual.live.TAG)
        outcomes.append(dict(family=family, law=law, draw=draw, arm=arm, **telemetry,
                             early=clocks['early']['gain'], sampled=clocks['sampled']['gain'],
                             final=clocks['final']['gain'], cumulative=trace['cumulative_gain'],
                             active=clocks['final']['active'], delay_active=is_delay, raw=trace['any_raw_loss'],
                             paid=trace['paid_loss'], scope=trace['scope_failure']))
    return outcomes


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    tasks = disclosed.tasks.MODES, disclosed.tasks.LATCH
    roster = ((family, law, draw) for family, draw in product(tasks, range(args.first_draw, args.first_draw + args.draws))
              for law in disclosed.regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
