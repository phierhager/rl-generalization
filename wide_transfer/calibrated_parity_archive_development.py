"""Test whether a checked decision relation can be rebound after a change."""

import argparse
from collections import defaultdict
from functools import cache
from itertools import permutations, product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import calibrated_parity_binding_development as binding


FIT, VERIFY = (4, 8, 16, 32), 12
RETAIN = .80
ARMS = 'relearn_decisions', 'rebind_archive'
WORLDS = 'objective', 'sensor_roles', 'report_symbols', 'command_meanings', 'new_decision'
WORDS = np.asarray(tuple(product((0, 1), repeat=4)))
WORD_INDEX = binding.indices(WORDS, (0, 1, 2, 3))
RELEVANT = binding.FIELDS[binding.RELEVANT]


def true_policy(world):
    root, a, b, s = WORDS.T
    if world == 'objective':
        desired = np.where((b ^ s) == (b ^ root), 2, b ^ s ^ 1)
    elif world == 'sensor_roles':
        desired = np.where((a ^ s) == (a ^ root), 2, a ^ s)
    elif world == 'report_symbols':
        desired = np.where((b ^ s) == (b ^ root ^ 1), 2, b ^ s)
    elif world == 'command_meanings':
        desired = np.asarray((2, 0, 1))[np.where((b ^ s) == (b ^ root), 2, b ^ s)]
    else:
        desired = (a + b + s + 2*root) % 3
    table = np.empty(len(WORDS), dtype=np.int8)
    table[WORD_INDEX] = desired
    return table


@cache
def transformations():
    input_order = [(0, *order) for order in permutations((1, 2, 3))]
    relabelled = [binding.indices(WORDS[:, order] ^ np.asarray(flips), (0, 1, 2, 3))
                  for order, flips in product(input_order, product((0, 1), repeat=4))]
    sources = np.empty((len(relabelled), len(WORDS)), dtype=np.intp)
    sources[:, WORD_INDEX] = np.asarray(relabelled)
    return sources, np.asarray(tuple(permutations((0, 1, 2))))


def archive(draw):
    histories, actions, returns = binding.assignments(draw, False, False)
    table = binding.nominate(binding.design(histories[:64], actions[:64], RELEVANT), returns[:64])
    encoded = np.empty(len(WORDS), dtype=np.int8)
    encoded[WORD_INDEX] = table[binding.indices(WORDS, RELEVANT)]
    return encoded


def retarget(old):
    sources, action_maps = transformations()
    options = old[sources]
    return np.unique(action_maps[:, options].reshape(-1, options.shape[-1]), axis=0)


def contexts(rng, resets):
    shape = (resets, binding.task.rounds, 4)
    words = rng.integers(0, 2, shape)
    words[..., 0] = words[:, :1, 0]
    return words


def returns(actions, desired):
    correct = actions == desired
    return .8 * correct.mean(axis=-1) + .2 * correct.all(axis=-1)


def nominate(options, words, action, payout):
    summaries = (options[:, words] == action).mean(axis=-1)
    centered = summaries - summaries.mean(axis=1, keepdims=True)
    y = payout - payout.mean()
    # Compare positive signed dependence of terminal gain on the nominated decisions.
    norm = np.sum(centered**2, axis=1)
    signal = np.maximum(0., centered @ y)
    ranking = signal**2 / (norm + .02)
    return options[int(np.argmax(ranking))]


def exact_gain(decision, true):
    per_word = decision[WORD_INDEX] == true[WORD_INDEX]
    p = np.asarray([per_word[WORDS[:, 0] == ctx].mean() for ctx in (0, 1)])
    return float(.8*p.mean() + .2*(p**binding.task.rounds).mean())


def cold_fit(histories, choices, payoffs):
    fields, policy = binding.fit(histories, choices, payoffs)[binding.SELECTED]
    out = np.empty(len(WORDS), dtype=np.int8)
    out[WORD_INDEX] = policy[binding.indices(WORDS, fields)]
    return out


def study(first, draws):
    for draw in range(first, first+draws):
        original = archive(draw)
        archive_options = retarget(original)
        rng = np.random.default_rng((draw, 66419))
        history = contexts(rng, max(FIT))
        actions = rng.integers(0, 3, history.shape[:-1])
        encoded = binding.indices(history, (0, 1, 2, 3))
        validation = binding.indices(contexts(rng, VERIFY), (0, 1, 2, 3))
        for world in WORLDS:
            target = true_policy(world)
            observed = returns(actions, target[encoded])
            available = max(exact_gain(policy, target) for policy in archive_options)
            for n in FIT:
                cold = cold_fit(history[:n], actions[:n], observed[:n])
                repair = nominate(archive_options, encoded[:n], actions[:n], observed[:n])
                for arm, policy in zip(ARMS, (cold, repair), strict=True):
                    check = float(returns(policy[validation], target[validation]).mean())
                    truth = exact_gain(policy, target)
                    yield dict(draw=draw, world=world, rows=n, arm=arm, archive_size=len(archive_options),
                               archive_best_gain=available, actual_gain=truth, validation_gain=check,
                               passed=check>=RETAIN, retained_gain=truth if check>=RETAIN else 0.)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['world'], row['rows'], row['arm']].append(row)
    for (world, rows, arm), cases in sorted(groups.items()):
        yield dict(world=world, rows=rows, arm=arm, draws=len(cases),
                   **{key:mean(r[key] for r in cases) for key in ('archive_size','archive_best_gain','actual_gain',
                                                                 'validation_gain','passed','retained_gain')},
                   false_pass=mean(r['passed'] and r['actual_gain']<RETAIN for r in cases))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=256)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--summary', type=Path, required=True)
    args = cli.parse_args()
    rows = list(study(args.first_draw, args.draws))
    write_csv(args.output, rows)
    write_csv(args.summary, list(summarize(rows)))
