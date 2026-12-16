"""Distinguish mapping error, uncovered readings and changed value in observation repair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import observation_binding_development as binding
from wide_transfer import observation_binding_transfer_external as disclosed


FRESH, LEARNED, RESTRICTED, COMPLETE, COMPOSED = ARMS = (
    'fresh_return_fit', 'learned_binding_only', 'true_binding_same_coverage', 'true_binding_full_coverage',
    'compose_bound_and_fresh')
NAMESPACE = 'disclosed-decision-relevant-binding-composition'
fitted, model, protected = binding.fitted, binding.model, binding.comparison.protected


class Composition:
    """At a mapped decision readout reuse archived actions, and otherwise use the current fit."""

    guards, table = {}, {}

    def __init__(self, archived, current, mapping):
        self.archived, self.current, self.mapping = archived, current, mapping
        self.fallback, self.representation = current.fallback, self

    def start(self, observation):
        return (self.archived.representation.start(observation), self.current.representation.start(observation),
                model.unwrap(observation) in self.mapping)

    def advance(self, state, command, observation):
        before, now, _ = state
        return (self.archived.representation.advance(before, command, observation),
                self.current.representation.advance(now, command, observation), model.unwrap(observation) in self.mapping)

    def action(self, state, remaining, abort=False):
        before, now, bound = state
        return self.archived.action(before, remaining, abort) if bound else self.current.action(now, remaining, abort)


def true_binding(task, law, vocabulary):
    if law != 'observation':
        return dict(zip(vocabulary, vocabulary, strict=True))
    if hasattr(task, 'permutation'):
        full = task.permutation
        if len(set(full.values())) < len(full):
            return None
        return {full.get(word, word): word for word in vocabulary}
    return {(task.scale * word + task.offset) % task.modulus: word for word in vocabulary}


def evaluate_on(design, identity):
    family, law, draw = identity
    base = dict(family=family, law=law, draw=draw)
    if not design.FAMILIES[family].qualified:
        return [dict(base, arm=arm, refused=True, measured=0, assessment_charge=0) for arm in ARMS]
    seed = f'{NAMESPACE}:{family}:{draw}'

    def fit(trials, capability, count, label):
        reference = design.reference(trials.world)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        actor = fitted.DeadlineController(binding.exploration.Repeated(commands, reference.fallback, f'{seed}:{label}:commands'))
        records = fitted.histories(trials.gather(actor, count, label))
        return records, commands, reference, trials.span - 1

    source, source_cost = protected(design, family, 'stationary', f'{seed}:archive', binding.ARCHIVE,
                                   lambda trials, cap: fit(trials, cap, binding.ARCHIVE, 'source'))
    target, repair_cost = protected(design, family, law, f'{seed}:target', binding.CURRENT,
                                   lambda trials, cap: fit(trials, cap, binding.CURRENT, 'target'))
    logged, commands, old_reference, horizon = source
    new_logs, new_commands, reference, new_horizon = target
    if (commands, horizon) != (new_commands, new_horizon):
        raise ValueError('the binding assay requires the same allowable command interface and horizon')
    old_fit = model.fit_returns(logged, commands, model.HISTORY, horizon)
    fresh_fit = model.fit_returns(new_logs, commands, model.HISTORY, horizon)
    vocabulary = old_fit[0].labels
    matches = [binding.identify(binding.profiles(logged[fold::2], commands, horizon, vocabulary),
                                binding.profiles(new_logs[fold::2], commands, horizon)) for fold in (0, 1)]
    mapped = {word: old for word, old in matches[0].items() if matches[1].get(word) == old}
    transport = any(word != old for word, old in mapped.items())
    if not transport:
        mapped = {}
    retained = binding.controller(old_fit, commands, old_reference)
    fresh = binding.controller(fresh_fit, commands, reference)
    learned = binding.controller(old_fit, commands, reference, mapped)
    composed = fitted.DeadlineController(Composition(learned, fresh, mapped)) if mapped else fresh

    # Evaluator microscopy computes true decoding only after both learned controllers are frozen.
    truth = true_binding(design.TASKS[family], law, vocabulary)
    restricted = None if truth is None else {word: truth[word] for word in mapped if word in truth}
    candidates = {FRESH: fresh, LEARNED: learned, COMPOSED: composed}
    if truth is not None:
        candidates.update({RESTRICTED: binding.controller(old_fit, commands, reference, restricted),
                           COMPLETE: binding.controller(old_fit, commands, reference, truth)})

    def assess(policy, regime, label, count):
        def returns(trials, _capability):
            results = trials.gather(policy, count, label)
            if len(results) != count:
                raise ValueError('the assay needs fresh complete protected outcomes')
            return mean(value for _, value in results)

        return protected(design, family, regime, f'{seed}:{label}', count, returns)

    floor = design.FAMILIES[family].baseline
    archive_value, archive_cost = assess(retained, 'stationary', 'source_assessment', binding.ASSESS)
    width = design.ceiling(family, law) - floor
    rows = []
    for arm in ARMS:
        if arm not in candidates:
            rows.append(dict(base, arm=arm, refused=False, available=False, binding_pairs=len(mapped)))
            continue
        policy = candidates[arm]
        screened, screen_cost = assess(policy, law, 'independent_screen', binding.SCREEN)
        value, assessment_cost = assess(policy, law, 'independent_assessment', binding.ASSESS)
        passed = screened >= floor + binding.SCREEN_GAIN * (1. - floor)
        gain = (value - floor) / width
        rows.append(dict(base, arm=arm, refused=False, available=True, passed=passed, scope_failure=False,
                         gain=gain, offered_gain=gain if passed else 0., measured=repair_cost+screen_cost,
                         source_charge=source_cost, source_assessment_charge=archive_cost, assessment_charge=assessment_cost,
                         binding_pairs=len(mapped), correct_pairs=None if truth is None else sum(truth.get(word) == old for word, old in mapped.items()),
                         source_gain=(archive_value - floor) / (design.ceiling(family, 'stationary') - floor)))
    return rows


def cases(first_draw, draws):
    from wide_transfer import prefix_comparison_transfer_external as prior

    for panel, families in ((disclosed, (*disclosed.NOMINATIONS, disclosed.REFUSAL)),
                             (prior, ('irreversible_stochastic_redundant_placement', 'irreversible_delayed_stack_moment'))):
        for family in families:
            laws = panel.regimes(family) if family == panel.REFUSAL else ('stationary', 'observation', 'objective')
            for law, draw in product(laws, range(first_draw, first_draw + draws)):
                yield panel.__name__, (family, law, draw)


def evaluate(case):
    name, identity = case
    return evaluate_on(import_module(name), identity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases(args.first_draw, args.draws)) for row in group])
