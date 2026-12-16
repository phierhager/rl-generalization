"""Enumerate when a disclosed pressure law intersects an optimal completion."""

from itertools import combinations_with_replacement, product

from wide_transfer.escalated_evidence_external_tasks import PrefixMerges, merge_plan, merged


def two_smallest_cost(weights):
    cost = 0
    while len(weights) > 1:
        weights, combined, _ = merged(weights, 0)
        cost += combined
    return cost


def outcomes():
    contexts = matching = smallest_first = 0
    for weights in combinations_with_replacement(range(1, 13), PrefixMerges.SIZE):
        optimum, first = merge_plan(weights, False, False)
        contexts += 1
        matching += two_smallest_cost(weights) == optimum
        smallest_first += first == 0
    paths = aliased = misdirected = either = 0
    for actions in product(range(3), repeat=PrefixMerges.SIZE - 1):
        pairs = set(zip(actions, actions[1:]))
        repeated_large, redirected = (2, 2) in pairs, (0, 2) in pairs
        paths += 1
        aliased += repeated_large
        misdirected += redirected
        either += repeated_large or redirected
    return dict(contexts=contexts, optimal_smallest=matching, oracle_smallest_first=smallest_first,
                command_histories=paths, exposed_aliased=aliased, exposed_misdirected=misdirected, exposed_either=either)


if __name__ == '__main__':
    import json

    print(json.dumps(outcomes(), sort_keys=True))
