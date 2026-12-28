"""Compare fixed and adaptive queries when only one latent class can match."""

import argparse
from functools import cache
from itertools import combinations_with_replacement, product
from math import comb, prod
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.decision_factor_query_budget import fixed_mixture, least_expected_queries


def solver(classes, error, allowance, *, avoid_repeats=False):
    likelihood = (1.-error)/error

    @cache
    def posterior(votes):
        peak = max(votes)
        weights = tuple(likelihood**(value-peak) for value in votes)
        denominator = sum(weights)
        return tuple(value/denominator for value in weights)

    @cache
    def choices(votes, skip_first):
        state = posterior(votes)
        seen, options = set(), []
        for index in range(int(skip_first), classes):
            if votes[index] in seen:
                continue
            seen.add(votes[index])
            on = error + (1.-2.*error)*state[index]
            others = votes[:index]+votes[index+1:]
            successors = [(votes[index]+change, *others) for change in (1, -1)]
            if avoid_repeats:
                successors = [(item[0], *sorted(item[1:])) for item in successors]
            else:
                successors = [tuple(sorted(item)) for item in successors]
            options.append(((on, successors[0]), (1.-on, successors[1])))
        return tuple(options)

    def optimize(price):
        @cache
        def best(votes, remaining):
            feasible = [(max(posterior(votes)), 0.)]
            if remaining:
                for branches in choices(votes, avoid_repeats and remaining < allowance):
                    scored = [(probability, best(state, remaining-1)) for probability, state in branches]
                    feasible.append((sum(p*reward for p, (reward, _) in scored),
                                     1.+sum(p*cost for p, (_, cost) in scored)))
            return max(feasible, key=lambda point: (point[0]-price*point[1], -point[1]))

        return best((0,)*classes, allowance)

    return optimize


def fixed_accuracy(counts, error):
    alternatives = [tuple((2*matches-count, comb(count, matches)*error**matches*(1.-error)**(count-matches))
                          for matches in range(count+1)) for count in counts]
    likelihood = (1.-error)/error
    return sum(prod(value for _, value in combination)*likelihood**max(vote for vote, _ in combination)
               for combination in product(*alternatives))/len(counts)


def rows():
    allowance, decisions = 15, 6
    for classes, error in product((3, 4), (.025, .10, .20)):
        solver_free = solver(classes, error, allowance)
        solver_nonrepeating = solver(classes, error, allowance, avoid_repeats=True)
        max_free = solver_free(0.)[0]
        max_nonrepeating = solver_nonrepeating(0.)[0]
        fixed = [(fixed_accuracy(counts, error), sum(counts), counts)
                 for counts in combinations_with_replacement(range(allowance+1), classes) if sum(counts) <= allowance]
        maximum = max(fixed)[0]
        for target in (.80, .90, .95):
            required = target**(1./decisions)
            free = least_expected_queries(solver_free, required) if required <= max_free else None
            nonrepeating = least_expected_queries(solver_nonrepeating, required) if required <= max_nonrepeating else None
            before = fixed_mixture(fixed, required) if required <= maximum else None
            if (free is not None and nonrepeating is not None and free > nonrepeating+1.e-6
                    or free is not None and before is not None and free > before+1.e-6):
                raise ValueError('the unrestricted policy must contain fixed and nonrepeating alternatives')
            yield dict(classes=classes, nominal_error=error, terminal_target=target, per_decision_target=required,
                       max_fixed_success=maximum**decisions, max_adaptive_success=max_free**decisions,
                       max_no_repeat_success=max_nonrepeating**decisions,
                       fixed_expected_queries=None if before is None else decisions*before,
                       adaptive_expected_queries=None if free is None else decisions*free,
                       no_repeat_expected_queries=None if nonrepeating is None else decisions*nonrepeating)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.output, list(rows()))
