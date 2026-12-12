"""Separate recurrent policy construction from the evidence available to fit it."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_panel as design
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.recurrent_option_learning import ANY, DEPTH, REFERENCE_RESETS, RULE_LIMIT
from wide_transfer.recurrent_option_learning import discover, propose, screen, signatures
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1842820, 1842828)
FIT_BUDGET = 18_000
ARMS = ('protected_fit', 'witness_reference_contexts', 'witness_discovered_contexts', 'witness_all_contexts')


def record_labels(reader, teacher, reference, deadline, floor):
    labels, following_reference = Counter(), Counter()
    all_keys = set()
    cap = reader.interface.horizon+1
    for _ in range(REFERENCE_RESETS):
        if reader.spent + cap > deadline:
            break
        trace = protected_trial(reader, teacher, floor, reader.spent + cap)
        observation, recent = trace.observation, ()
        state = reference.representation.start(observation)
        for remaining, command, outcome in trace.trace:
            if remaining > 1:
                keys = signatures(observation, recent)
                all_keys.update(keys)
                labels.update((feature, command) for feature in keys)
                if reference.action(state, remaining) == command:
                    following_reference.update(keys)
            state = reference.representation.advance(state, command, outcome.observation)
            recent, observation = (*recent, observation)[-DEPTH:], outcome.observation
    return labels, following_reference, all_keys


def project(labels, reference_matches, keys, alternatives, limit):
    best = {}
    for feature, command in product(sorted(keys), alternatives):
        improvement = labels[feature, command] - reference_matches[feature]
        candidate = improvement, feature, command
        if improvement > 0 and (feature[1] not in best or candidate > best[feature[1]]):
            best[feature[1]] = candidate
    return tuple((feature, (command,)) for _, feature, command in sorted(best.values(), reverse=True)[:limit])


def fit_projection(world, reference, capability, deadline, _seed, floor, score, *, law, class_name, panel):
    start = world.spent
    keys, alternatives = discover(world, reference, capability, deadline, floor, score)
    teacher = DeadlineController(panel.witness(world, law))
    raw_reader = CheckedTrials(world)
    labels, ref_matches, teacher_keys = record_labels(raw_reader, teacher, reference, deadline, floor)
    contexts = keys if class_name == ARMS[1] else teacher_keys
    limit = RULE_LIMIT if class_name != ARMS[3] else len(contexts)
    learned = project(labels, ref_matches, contexts, alternatives, limit)
    sequences = (*((action,) for action in alternatives),
                 *((a, b) for a, b in product(alternatives, repeat=2) if a != b))
    candidates = [(f'global-{index}', ((ANY, sequence),)) for index, sequence in enumerate(sequences)]
    if learned:
        candidates.append(('witness-projection', learned))
    before_screen = world.spent
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ranked, status = screen(world, checked, reference, capability, candidates, deadline, floor, score)
    return ranked, status, dict(start=start, global_charge=0, feature_count=len(contexts),
                                global_positive=sum(name.startswith('global') for _, name, _ in ranked),
                                fit_charge=before_screen-start, scope_charge=world.spent-before_screen,
                                rules=len(learned), teacher_label_contexts=len(teacher_keys))


def case(identity, panel_name=design.__name__):
    panel = import_module(panel_name)
    law = identity[1]
    builders = (propose, *(partial(fit_projection, law=law, class_name=arm, panel=panel) for arm in ARMS[1:]))
    return [dict(arm=arm, **assess(identity, build=build, fit_limit=FIT_BUDGET, panel=panel))
            for arm, build in zip(ARMS, builders, strict=True)]


def report(output, workers, panel=design.__name__, draw_start=DRAWS.start):
    registry = import_module(panel)
    draws = range(draw_start, draw_start+len(DRAWS))
    tasks = [(family, law, draw) for family, spec in registry.FAMILIES.items() if spec.qualified
             for law, draw in product(registry.regimes(family), draws)]
    evaluate = partial(case, panel_name=panel)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(evaluate, tasks, chunksize=2) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--panel', default=design.__name__)
    parser.add_argument('--draw-start', type=int, default=DRAWS.start)
    report(**vars(parser.parse_args()))
