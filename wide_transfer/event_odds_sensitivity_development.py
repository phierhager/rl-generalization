"""Use identical observable logs in three worlds with different hidden selection."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import event_odds_sensitivity as sensitivity


GROUP = np.asarray((.49, .38, .13))
NATURAL = np.asarray((.25, .22, .13))
LOGGED_PAID = np.asarray(((.46, .53, .56), (.81, .76, .88)))
LOGGED_HARM = np.asarray(((.015, .017, .020), (.012, .019, .022)))
HIDDEN = {
    'invariant': (LOGGED_PAID[1], LOGGED_HARM[1]),
    'moderate': (np.asarray((.70, .65, .79)), np.asarray((.019, .029, .032))),
    'reversal': (np.asarray((.34, .40, .32)), np.asarray((.15, .13, .23))),
}
SCOPES = tuple(scope for size in range(1, len(GROUP) + 1) for scope in combinations(range(len(GROUP)), size))
SAMPLE_SIZES, SENSITIVITY = (4096, 16384, 65536), (1., 1.25, 1.50, 2., 3., 13.)


def observational_log(size, seed):
    stream = np.random.default_rng(seed)
    group = stream.choice(len(GROUP), size, p=GROUP)
    action = (stream.random(size) <= NATURAL[group]).astype(int)
    outcome = stream.random(size)
    paid = (outcome < LOGGED_PAID[action, group]).astype(float)
    harm = outcome > 1. - LOGGED_HARM[action, group]
    return group, action, paid, harm


def severity(name):
    paid, harm = HIDDEN[name]
    linked = np.asarray((paid, harm, 1. - paid - harm))
    compatible = np.asarray((LOGGED_PAID[1], LOGGED_HARM[1], 1. - LOGGED_PAID[1] - LOGGED_HARM[1]))
    ratio = linked / compatible
    return float(max(ratio.max(), 1. / ratio.min()))


def truth(scope, name):
    selected = np.isin(np.arange(len(GROUP)), scope)
    changed = GROUP * (1. - NATURAL) * selected
    total = GROUP * (NATURAL * LOGGED_HARM[1] + (1. - NATURAL) * LOGGED_HARM[0])
    paid, harmful = HIDDEN[name]
    gain = changed @ (paid - LOGGED_PAID[0])
    total += changed * (harmful - LOGGED_HARM[0])
    return gain, float(total.sum()), float(total[selected].sum() / GROUP[selected].sum())


def comparison(draw):
    log = observational_log(max(SAMPLE_SIZES), draw)
    records = []
    for size in SAMPLE_SIZES:
        received = tuple(column[:size] for column in log)
        for gamma in SENSITIVITY:
            certificates = sensitivity.validate(*received, SCOPES, gamma=gamma)
            selected = sensitivity.choose(certificates)
            for item in certificates:
                row = dict(draw=draw, logs=size, gamma=gamma, groups='-'.join(map(str, item.groups)),
                           selected=item == selected, gain_lower=item.gain_lower, harm_upper=item.harm_upper,
                           exposure_lower=item.exposure_lower, conditional_upper=item.conditional_harm_upper)
                for name in HIDDEN:
                    actual, harm, conditional = truth(item.groups, name)
                    row.update({f'{name}_gain': actual, f'{name}_harm': harm, f'{name}_conditional': conditional,
                                f'{name}_gamma': severity(name)})
                records.append(row)
    return records


if __name__ == '__main__':
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument('--first-draw', type=int, required=True)
    options.add_argument('--draws', type=int, default=8)
    options.add_argument('--output', type=Path, required=True)
    args = options.parse_args()
    write_csv(args.output, [row for seed in range(args.first_draw, args.first_draw + args.draws) for row in comparison(seed)])
