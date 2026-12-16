"""Discover an encoded split process and test its unseen compositions."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv


MODULI, DRAWS, CHECKS, HORIZON = (251, 257, 263), 32, 4, 5
PLANS = tuple(product(range(3), repeat=HORIZON))


@dataclass(frozen=True)
class Shape:
    vertices: int
    stack: bool
    right_first: bool
    binding: tuple


SHAPES = tuple(Shape(n, stack, right, actions) for n, stack, right, actions in product(
    range(6, 12), (False, True), (False, True), permutations(range(3))))


@lru_cache(maxsize=65536)
def local_history(shape, plan, *, latent=False):
    pending = []
    current = (0, shape.vertices - 1)
    words = [current[1]]
    overlap = 1
    prior = None
    for action in plan:
        if current is None:
            words.append(None)
            continue
        binding = shape.binding[action]
        left, right = current
        pivot = (left + 1, (left + right) // 2, right - 1)[binding]
        pending.extend(pair for pair in ((pivot, right), (left, pivot)) if pair[1] - pair[0] > 1)
        # The ordering of the newly produced intervals still matters with an existing frontier.
        if shape.right_first and right - pivot > 1 and pivot - left > 1:
            pending[-2], pending[-1] = pending[-1], pending[-2]
        overlap = max(overlap, len(pending))
        delay = latent and binding == prior == 1 and len(pending) >= 3
        current = pending.pop(-1 if shape.stack ^ delay else 0) if pending else None
        words.append(current[0] * shape.vertices + current[1] if current is not None else None)
        prior = binding
    return tuple(words), overlap


@dataclass(frozen=True)
class Chart:
    modulus: int
    slope: int
    offset: int

    def apply(self, words):
        return tuple((word * self.slope + self.offset) % self.modulus if word is not None else None for word in words)


@lru_cache(maxsize=65536)
def predicted(shape, chart, plan):
    return chart.apply(local_history(shape, plan)[0])


def possible(logs, moduli=MODULI):
    first_plan, first_words = logs[0]
    root, next_word = first_words
    for shape, modulus in product(SHAPES, moduli):
        words, _ = local_history(shape, first_plan)
        if next_word is None or words[-1] is None or max(root, next_word) >= modulus:
            continue
        slope = (next_word - root) * pow(words[-1] - words[0], -1, modulus) % modulus
        chart = Chart(modulus, slope, (root - slope * words[0]) % modulus)
        if all(predicted(shape, chart, plan) == outcome for plan, outcome in logs):
            yield shape, chart


def select_probe(models, available, rng, mode):
    if mode == 'uniform':
        return rng.choice(available)
    best = None
    for plan in available:
        partition = Counter(predicted(shape, chart, plan) for shape, chart in models)
        if mode in ('disagreement', 'disagreement_then_uniform'):
            rank = (-max(partition.values()),)
        else:
            pending = min(local_history(shape, plan)[1] for shape, _ in models)
            rank = (-max(partition.values()), pending)
        if best is None or rank > best[0]:
            best = rank, plan
    if best[0][0] == -len(models):
        if mode == 'disagreement':
            return None
        if mode == 'disagreement_then_uniform':
            return rng.choice(available)
    return best[1]


def experiment(law, draw, *, matched_budget):
    namespace = 'disclosed-matched-budget-graph' if matched_budget else 'disclosed-irreversible-graph'
    rng = Random(f'{namespace}:{draw}')
    shape = Shape(rng.randint(9, 11), law != 'fifo', bool(rng.getrandbits(1)), tuple(rng.sample(range(3), 3)))
    modulus = rng.choice(MODULI)
    chart = Chart(modulus, rng.randrange(1, modulus), rng.randrange(modulus))

    def oracle(plan):
        return chart.apply(local_history(shape, plan, latent=law == 'latent_order_change')[0])

    initial = [((action,), oracle((action,))) for action in range(3)]
    initial_models = tuple(possible(initial))
    if not initial_models:
        raise ValueError('isolated actions must support both admitted traversal rules')
    heldout = set(rng.sample(PLANS, 48))
    disagreement = 'disagreement_then_uniform' if matched_budget else 'disagreement'
    for mode in ('uniform', disagreement, 'composition'):
        models, tests = initial_models, []
        for _ in range(CHECKS):
            if not models:
                break
            eligible = [plan for plan in PLANS if plan not in tests and plan not in heldout]
            plan = select_probe(models, eligible, rng, mode)
            if plan is None:
                break
            tests.append(plan)
            reading = oracle(plan)
            models = tuple((hypothesis, coding) for hypothesis, coding in models
                           if predicted(hypothesis, coding, plan) == reading)
        resolved, wrong, composition_depth = 0, 0, 0
        for plan in heldout:
            answers = {predicted(hypothesis, coding, plan) for hypothesis, coding in models}
            if len(answers) == 1:
                resolved += 1
                wrong += answers.pop() != oracle(plan)
        if tests:
            composition_depth = max(local_history(shape, plan, latent=law == 'latent_order_change')[1] for plan in tests)
        yield dict(law=law, draw=draw, mode=mode, models_after_isolated=len(initial_models), remaining=len(models),
                   tests=len(tests), max_pending_tested=composition_depth, falsified=not models,
                   assessed=len(heldout), resolved=resolved, wrong=wrong)


def study(*, matched_budget):
    for law, draw in product(('stack', 'fifo', 'latent_order_change'), range(DRAWS)):
        yield from experiment(law, draw, matched_budget=matched_budget)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--matched-budget', action='store_true')
    args = parser.parse_args()
    write_csv(args.output, list(study(matched_budget=args.matched_budget)))
