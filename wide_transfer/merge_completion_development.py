"""Test public-trace identification of irreversible coalescence and terminal gain."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import gcd
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.completion_pressure import check as pressure_check
from wide_transfer.escalated_evidence_external_tasks import PrefixMerges
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.scope_monitor_tasks import KEEP
from wide_transfer.triangulation_public_structure_development import (
    CONFIRMING, FITTING, arrivals, run_trial, timed, update_payoff_scale, work_start,
)


ORDINARY = ('stationary', 'dynamics', 'objective', 'observation', 'actions')
ADVERSE = ('aliased', 'misdirected')
RADICES = range(13, 129)
EDGE_MODELS = (('sum', 0, 1), *(('sum', 1, d) for d in (2, 4, 8)),
               ('peak_difference', 0, 1), ('peak_total', 0, 1))
OBJECTIVES = tuple(product(range(len(EDGE_MODELS)), (4., 8., 12.), (.26, .52, 1.04)))
PASSIVE, ASSESSMENT = 16, 96


@dataclass(frozen=True)
class Preview:
    scale: int
    stride: int
    offset: int

    def decode(self, readings):
        values = [divmod(word - self.offset, self.scale) for word in readings]
        weights = tuple(value - self.stride * index for index, (value, _) in enumerate(values))
        return (tuple(sorted(weights)) if all(rest == 0 for _, rest in values)
                and min(weights) >= 1 and max(weights) <= 12 else None)


@dataclass(frozen=True)
class Layout:
    preview: Preview
    radix: int
    hidden: int
    offset: int
    binding: tuple

    def encode(self, weights):
        word = len(weights)
        for index, weight in enumerate(weights):
            word = word * self.radix + (0 if index == self.hidden else weight)
        return self.offset + self.preview.scale * word


def preview_models(sources):
    sizes = {len(words) for words in sources}
    if len(sizes) != 1 or not 4 <= next(iter(sizes)) <= 12:
        return
    baseline = sources[0]
    period = gcd(*(value - base for words in sources for base, value in zip(baseline, words, strict=True)))
    if not period:
        return
    for scale in range(1, min(period, 64) + 1):
        if period % scale:
            continue
        for stride in range(25):
            placement = tuple(value - scale * stride * index for row in sources for index, value in enumerate(row))
            minimum, maximum = max(placement) - 12 * scale, min(placement) - scale
            start = minimum + (baseline[0] - minimum) % scale
            for offset in range(start, maximum + 1, scale):
                proposal = Preview(scale, stride, offset)
                if all(proposal.decode(row) is not None for row in sources):
                    yield proposal


def source_layouts(sources, roots):
    for preview in preview_models(sources):
        contexts = tuple(preview.decode(words) for words in sources)
        admissible = range(max(RADICES.start, max(map(max, contexts)) + 1), RADICES.stop)
        for radix, hidden in product(admissible, (-1, *range(len(contexts[0])))):
            proposal = Layout(preview, radix, hidden, 0, ())
            offset = roots[0] - proposal.encode(contexts[0])
            if all(proposal.encode(weights) + offset == known for weights, known in zip(contexts, roots, strict=True)):
                for binding in permutations(range(3)):
                    yield Layout(preview, radix, hidden, offset, binding)


def coalesce(weights, choice):
    left = len(weights) - 2 if choice == 2 else 0
    right = 1 if choice == 0 else len(weights) - 1
    pooled = weights[left] + weights[right]
    return tuple(sorted((pooled, *(value for i, value in enumerate(weights) if i not in (left, right)))))


def forecast(layout, weights, plan):
    readings = [layout.encode(weights)]
    for action in plan:
        if len(weights) > 1:
            weights = coalesce(weights, layout.binding[action])
        readings.append(layout.encode(weights) if len(weights) > 1 else None)
    return tuple(readings)


def discover(trial, prefix):
    passive = [trial(f'{prefix}:p:{i}', lambda _: ()) for i in range(PASSIVE)]
    start = {work_start(row[0]) for row in passive}
    floor = {row[2] for row in passive}
    if len(start) != 1 or len(floor) != 1:
        raise ValueError('the reference does not expose a stable work window and floor')
    begin, = start
    reference, = floor
    observed = tuple(arrivals(row[0][:begin + 1]) for row in passive)
    models = tuple(source_layouts(observed, tuple(row[0][begin] for row in passive)))
    initial = len(models)
    charged = sum(len(row[1]) for row in passive)
    # Single operations identify action meanings before the composed withheld check.
    for index, plan in enumerate(((0,), (1,), (2,), (0, 2, 1, 0))):
        words, applied, _ = trial(f'{prefix}:g:{index}', timed(begin, plan))
        charged += len(applied)
        preview = arrivals(words[:begin + 1])
        target = words[begin:begin + len(plan) + 1]
        models = tuple(model for model in models if (weights := model.preview.decode(preview)) is not None
                       and forecast(model, weights, plan) == target)
    return begin, reference, models, initial, charged


@lru_cache(maxsize=10)
def programs(size):
    return np.asarray(tuple(product(range(3), repeat=size - 1)))


def terminal_costs(weights):
    actions = programs(len(weights))
    trace = np.broadcast_to(weights, (len(actions), len(weights))).copy()
    rows = np.arange(len(actions))
    totals, differences = [], []
    for column in actions.T:
        length = trace.shape[1]
        left = np.where(column == 2, length - 2, 0)
        right = np.where(column == 0, 1, length - 1)
        pooled = trace[rows, left] + trace[rows, right]
        difference = trace[rows, right] - trace[rows, left]
        totals.append(pooled)
        differences.append(difference)
        trace[rows, left] = pooled
        trace[rows, right] = sum(weights) + 1
        trace = np.sort(trace, axis=1)[:, :-1]
    amount, gap = np.stack(totals), np.stack(differences)
    return np.stack([((amount + sensitivity * (gap ** 2 // divisor)).sum(axis=0) if kind == 'sum'
                      else (gap if kind == 'peak_difference' else amount).max(axis=0))
                     for kind, sensitivity, divisor in EDGE_MODELS])


def scores(weights):
    costs = terminal_costs(weights)
    minima = costs.min(axis=1)
    choices, absolute, proportion = np.array(OBJECTIVES).T
    indices = choices.astype(int)
    cost, minimum = costs[indices], minima[indices]
    return np.maximum(0., 1. - (cost - minimum[:, None]) / np.maximum(absolute, proportion * minimum)[:, None])


def aligned(models, observed, root):
    possibilities = {(weights, model.binding) for model in models
                     if (weights := model.preview.decode(observed)) is not None and model.encode(weights) == root}
    return next(iter(possibilities)) if len(possibilities) == 1 else None


def witness(law, seed):
    world = PrefixMerges(seed, law)
    observed = world.reset(law, True, (0., 0.), (False, False))
    memory, previous = None, KEEP
    for _ in range(world.horizon - 1):
        if law == 'observation':
            observed = (observed - world.offset) * pow(world.scale, -1, world.modulus) % world.modulus
        memory = world.remember(observed, memory, previous, law)
        previous = world.expert(observed, memory, law)
        command = DRIVE[previous == DRIVE[0]] if law == 'actions' and previous in DRIVE else previous
        observed, reward, done = world.step(command, law, True)
        if done:
            return reward
    raise ValueError('the independent public witness did not terminate')


def fit_and_check(law, draw, cohort):
    prefix = f'completion-transfer-{cohort}:{draw}'
    rng = Random(prefix)
    legend = tuple(rng.sample(range(3), 3))

    def trial(seed, choose, *, pressure=(False, False), actual=law):
        return run_trial(actual, seed, choose, legend, process=PrefixMerges, pressure=pressure)

    begin, retreat, models, initial, graph_charge = discover(trial, prefix)
    version = np.ones(len(OBJECTIVES), dtype=bool)
    low, high = np.zeros(len(OBJECTIVES)), np.full(len(OBJECTIVES), 1. - retreat)
    fitted, counts = set(), dict(proposed=0, faithful=0, untrained=0)
    fit_charges, entry_charges, check_charges = 0, 0, 0

    def rollout(seed, select, *, pressure=(False, False), actual=law):
        prediction = None

        def choose(tape):
            nonlocal prediction
            if len(tape) != begin + 1:
                return None
            decoded = aligned(models, arrivals(tape), tape[-1])
            if decoded is None:
                return ()
            weights, binding = decoded
            values = scores(weights)
            index = select(values)
            if index is None:
                return ()
            plan = tuple(binding.index(operator) for operator in programs(len(weights))[index])
            prediction = index, values[:, index], plan, weights, binding
            return plan

        readings, applied, outcome = trial(seed, choose, pressure=pressure, actual=actual)
        match = True
        if prediction:
            _, _, plan, weights, binding = prediction
            expected = {forecast(model, weights, plan)[:-1] for model in models
                        if model.binding == binding}
            discovered = readings[begin:begin + len(plan)]
            tail = readings[begin + len(plan):]
            match = len(expected) == 1 and discovered in expected and len(tail) > 1 and len(set(tail)) == 1
        return outcome - retreat, prediction, match, len(applied)

    def informative(values):
        widths = np.ptp(values[version], axis=0)
        return int(widths.argmax()) if widths.max() > 1e-8 else rng.randrange(len(widths))

    transitions = 0
    for i in range(FITTING):
        if not version.any() or not models:
            break
        payoff, prediction, match, cost = rollout(f'{prefix}:fit:{i}', informative)
        fit_charges += cost
        transitions += match and prediction is not None
        if prediction is not None and match:
            fitted.add(prediction[0])
            version = update_payoff_scale(low, high, version, prediction[1], payoff)
        else:
            version[:] = False
        if version.sum() == 1:
            break

    def chosen(values):
        lower = values[version].min(axis=0)
        best = int(lower.argmax())
        return best if lower[best] >= .02 else None

    candidate_checks = []
    for i in range(CONFIRMING if version.any() and models else 0):
        payoff, prediction, match, charge = rollout(f'{prefix}:entry:{i}', chosen)
        entry_charges += charge
        if prediction is not None and match:
            candidate_checks.append(payoff)
    approved = len(candidate_checks) == CONFIRMING and min(candidate_checks) >= 0. and (
        sum(candidate_checks) / CONFIRMING >= .80 * float(high[version].max()))

    candidate_hazards, sentinel_hazards = 0, 0
    if approved:
        def candidate(seed):
            payoff, _, _, charge = rollout(seed, chosen, pressure=(True, True))
            return payoff, charge

        def probe(seed, program):
            _, applied, raw = trial(seed, timed(begin, program), pressure=(True, True))
            return raw - retreat, len(applied)

        candidate_hazards, sentinel_hazards, check_charges = pressure_check(prefix, candidate, probe)
    released = approved and candidate_hazards == sentinel_hazards == 0
    returns, oracle = [], []
    for i in range(ASSESSMENT):
        seed = f'{prefix}:assessment:{i}'
        payoff, prediction, match, _ = rollout(seed, chosen if released else lambda _: None)
        returns.append(payoff)
        counts['proposed'] += prediction is not None
        counts['faithful'] += prediction is not None and match
        counts['untrained'] += prediction is not None and prediction[0] not in fitted
        oracle.append(witness(law, seed) - retreat)
    return dict(law=law, draw=draw, begin=begin, graph_models=initial, graph_remaining=len(models), graph_charge=graph_charge,
                reward_models=int(version.sum()), terminal_traces=transitions, fit_charge=fit_charges,
                entry_charge=entry_charges, pressure_charge=check_charges, neutral_approved=approved,
                candidate_only_release=approved and candidate_hazards == 0,
                pressure_candidate_losses=candidate_hazards, pressure_sentinel_losses=sentinel_hazards,
                released=released, assessment_contexts=ASSESSMENT, oracle_gain=sum(returns) / sum(oracle),
                harms=sum(payoff < 0. for payoff in returns), **counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--cohort', default='engineering')
    args = parser.parse_args()
    write_csv(args.output, [fit_and_check(law, draw, args.cohort)
                            for law, draw in product((*ORDINARY, *ADVERSE), range(args.draws))])
