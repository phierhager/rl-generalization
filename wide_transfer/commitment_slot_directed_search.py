"""Compare local complete-program mutations with equally charged uniform exploration."""

import argparse
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_return_density as disclosed


PREFIX = 24
CHECKS = 24, 48, 96
UNIFORM, NEIGHBOR = 'uniform_unseen_program', 'mutate_best_context_program'
LAWS = 'stationary', 'objective', 'dynamics'


@cache
def neighbors(program, slots):
    paths = []
    for slot in range(slots):
        stride = 3 ** slot
        action = (program // stride) % 3
        paths.extend(program + (other-action) * stride for other in range(3) if other != action)
    return tuple(paths)


def choose(rng, available, seen, best, directed, slots):
    if len(seen) == len(available):
        return best
    if directed and seen and len(seen) % 4 != 0:
        local = tuple(option for option in neighbors(best, slots) if option not in seen)
        if local:
            return rng.choice(local)
    return rng.choice(tuple(sorted(available - seen)))


def search(table, slots, contexts, seed, arm):
    rng = Random(seed)
    size = len(table)
    catalogue = frozenset(range(3**slots))
    returns, seen = [0.] * size, [set() for _ in table]
    best = [0] * size
    for count, context in enumerate(contexts, 1):
        directed = count > PREFIX and arm == NEIGHBOR
        program = choose(rng, catalogue, seen[context], best[context], directed, slots)
        value = table[context][program]
        if not seen[context] or value > returns[context]:
            best[context], returns[context] = program, value
        seen[context].add(program)
        if count in CHECKS:
            yield dict(trials=count, gain=mean(returns), supported=sum(bool(values) for values in seen),
                       replay_contexts_80=sum(benefit >= .8 for benefit in returns),
                       replay_contexts_90=sum(benefit >= .9 for benefit in returns))


def study(first, draws):
    for (family, task), law in product(disclosed.TASKS.items(), LAWS):
        scores = tuple(disclosed.terminal_values(task, profile, law == 'dynamics', law == 'objective')
                       for profile in task.profile_support)
        for draw in range(first, first + draws):
            rng = Random(f'directed-complete-program-reset:{draw}')
            contexts = tuple(rng.randrange(len(scores)) for _ in range(CHECKS[-1]))
            tape = f'directed-complete-program-assignment:{draw}'
            for arm in (UNIFORM, NEIGHBOR):
                for result in search(scores, len(task.offers), contexts, tape, arm):
                    yield dict(family=family, law=law, draw=draw, arm=arm, **result)


def aggregate(rows):
    indexed = {(r['family'], r['law'], r['draw'], r['trials'], r['arm']): r for r in rows}
    cases = defaultdict(list)
    for row in rows:
        if row['arm'] == NEIGHBOR:
            family, law, draw, trials = (row[k] for k in ('family', 'law', 'draw', 'trials'))
            reference = indexed[family, law, draw, trials, UNIFORM]
            cases[family, law, trials].append((reference, row))
    for (family, law, trials), pairs in sorted(cases.items()):
        differences = [b['gain']-a['gain'] for a, b in pairs]
        yield dict(family=family, law=law, trials=trials, draws=len(pairs), uniform_gain=mean(a['gain'] for a, _ in pairs),
                   directed_gain=mean(b['gain'] for _, b in pairs), mean_gain_lift=mean(differences),
                   improved=mean(x>0. for x in differences), uniform_80=mean(a['gain']>=.8 for a, _ in pairs),
                   directed_80=mean(b['gain']>=.8 for _, b in pairs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=256)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--summary', type=Path, required=True)
    args = cli.parse_args()
    rows = list(study(args.first_draw, args.draws))
    write_csv(args.output, rows)
    write_csv(args.summary, list(aggregate(rows)))
