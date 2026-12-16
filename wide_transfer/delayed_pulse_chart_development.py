"""Test whether waiting for a second or third response reveals a recoded chart."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import public_pulse_chart_development as pulse


DRAWS = range(2308400, 2308412)
LAGS = 3


def evaluate(identity):
    family, law, draw = identity
    panel, seed = pulse.readouts.FAMILIES[family], f'engineering-delayed-pulse-chart:{family}:{law}:{draw}'
    scout = pulse.model.CREDIT.ordinary.credit.protected_scout
    (training, commands, fallback, horizon, _, _), fitting_charge = scout(
        panel, identity, f'{seed}:fitting', count=pulse.FIT, with_witness=False)
    (checking, _, _, _, _, _), checking_charge = scout(
        panel, identity, f'{seed}:verification', count=pulse.VALIDATE, with_witness=False)
    immediate, first_charge = pulse.pulse_groups(panel, identity, f'{seed}:pulses', commands, fallback)
    delayed, long_charge = pulse.pulse_histories(panel, identity, f'{seed}:pulses', commands, fallback, LAGS)
    if delayed and immediate != pulse.lag_replies(delayed, 1):
        raise ValueError('the longer pulse check must reproduce the complete first-response evidence')
    train, held = pulse.evidence(training, commands), pulse.evidence(checking, commands)
    one, first_verified, _, _ = pulse.choose_chart(train, immediate, held)
    extended, verified, recovery_lag = one, first_verified, int(first_verified)
    candidates = {}
    if train is not None and delayed:
        max_reading = int(train[0].max())
        for lag in range(2, LAGS + 1):
            modulus = pulse.recovered_modulus(pulse.lag_replies(delayed, lag), max_reading)
            if modulus is not None:
                candidates.setdefault(modulus, lag)
        if not first_verified:
            hypotheses = tuple(option for modulus in candidates
                               for option in pulse.echo_hypotheses(immediate, max_reading, modulus))
            if hypotheses:
                extended, verified, _, _ = pulse.choose_hypothesis(train, held, hypotheses)
                recovery_lag = candidates[extended.modulus] if verified else 0

    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline

    def gain(chart):
        actor = pulse.fit_actor(chart, training, commands, fallback, horizon)
        if actor is None:
            return None
        trials, _ = pulse.review.probe(panel, family, law, f'{seed}:assessment', actor, pulse.ASSESS)
        return (mean(raw for _, _, raw in trials) - floor) / span

    first_gain = gain(one) if first_verified else None
    extended_gain = first_gain
    if verified and not first_verified:
        extended_gain = gain(extended)
    return dict(family=family, law=law, draw=draw, fit_charge=fitting_charge, validation_charge=checking_charge,
                immediate_charge=first_charge, extended_charge=long_charge,
                extra_moduli=len(candidates), immediate_verified=first_verified, extended_verified=verified,
                recovery_lag=recovery_lag, immediate_gain=first_gain, extended_gain=extended_gain)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = product(pulse.readouts.FAMILIES, ('dynamics', 'observation'), DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(evaluate, roster)))
