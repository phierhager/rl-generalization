"""Use the same live protection for coherent feedback and validated signal memory."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_coherent_event_service as coherent
from wide_transfer import checked_signal_window_rebinding_service as window
from wide_transfer import checked_signal_window_timing_service as timing


prior = coherent.prior
NAMESPACE = 'disclosed-coherent-feedback-and-validated-memory'
ARMS = 'checked_coherent_event', 'checked_window_rebinding', 'checked_coherent_window'


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == window.TAG:
        return window.previous.restore(reference, horizon, rules, evidence=evidence)
    return coherent.restore(reference, horizon, rules, evidence=evidence)


def evaluate(design, identity, namespace, *, signal_fit=window.train):
    routes = (*prior.DECLARED_ROUTES, coherent.TAG, window.TAG)
    with (patch.multiple(prior, collect=window.collect, restore=restore, Renewal=coherent.Renewal,
                         variable_continuation=partial(coherent.collect, coherent=True), DECLARED_ROUTES=routes),
          patch.multiple(prior.signals, train=signal_fit, matches=window.previous.matches)):
        return prior.evaluate(design, identity, namespace, use_signal=True)


def compare(design, identity, namespace, *, screen='separate'):
    reference = coherent.evaluate(design, identity, namespace)
    if screen == 'separate':
        middle = window.evaluate(design, identity, namespace)
        primary = evaluate(design, identity, namespace)
        arms = ARMS
    else:
        middle = evaluate(design, identity, namespace)
        trainer = partial(window.train, paired_screen=True) if screen == 'paired' else timing.train
        primary = evaluate(design, identity, namespace, signal_fit=trainer)
        arms = ARMS[0], ARMS[2], f'{screen}_coherent_window'
    outcomes = reference, middle, primary
    header = {key: value for key, value in outcomes[0].items() if key != 'arms'}
    if any({key: value for key, value in case.items() if key != 'arms'} != header for case in outcomes[1:]):
        raise ValueError('keep paired environment histories and clocks fixed across arms')
    return dict(header, arms={arm: next(iter(case['arms'].values())) for arm, case in zip(arms, outcomes, strict=True)})


def disclosed_cases(first_draw, count):
    from wide_transfer import verify_coherent_event_transfer as disclosed

    families = (disclosed.development.ALLOCATION, disclosed.development.INVESTMENT, *window.windows.FAMILIES)
    laws = window.windows.design.regimes(window.signal.FAMILY)
    return product(families, laws, range(first_draw, first_draw + count))


def disclosed_comparison(identity, *, screen):
    from wide_transfer import verify_coherent_event_transfer as disclosed

    family, _, _ = identity
    design = window.windows.design if family == window.signal.FAMILY else disclosed.panel(family)
    outcome = compare(design, identity, NAMESPACE, screen=screen)
    rows = []
    for arm, trace in outcome['arms'].items():
        row = window.previous.summarize(identity, arm, dict(outcome, arms={arm: trace}))
        row['coherent_releases'] = sum(trial['approval'] and trial['route'] == coherent.TAG for trial in trace['trials'])
        rows.append(row)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--screen', choices=('separate', 'paired', 'timing'), default='separate')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run = partial(disclosed_comparison, screen=args.screen)
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(run, disclosed_cases(args.first_draw, args.draws)) for row in group])
