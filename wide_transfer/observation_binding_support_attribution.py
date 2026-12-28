"""Measure archived action support before and after binding observed readings."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import read_csv, write_csv
from wide_transfer import observation_binding_development as study
from wide_transfer.scope_monitor_tasks import KEEP
from wide_transfer.verify import ROOT


SIGNED = ROOT / 'wide_transfer/observation-binding-development.csv'
FIRST, DRAWS, RARE = 2289200, 12, 5
PURE_RECODING = frozenset(('irreversible_two_pass_material_tempering', 'irreversible_stochastic_redundant_placement',
                           'irreversible_delayed_stack_moment'))


def decisions(episodes, fallback):
    for words, commands, _ in episodes:
        for phase, (word, command) in enumerate(zip(words[:-1], commands, strict=True)):
            if command != fallback:
                yield word, command, phase


def complete_history(words, commands, fallback, horizon):
    """Track support under a logger that binds one command to each current/previous reading pair."""
    bound, previous = {}, None
    for age, (word, command) in enumerate(zip(words[:-1], commands, strict=True)):
        if command == fallback:
            return age == horizon - 1, len(bound)
        kind = word, previous
        if bound.setdefault(kind, command) != command:
            return False, len(bound)
        previous = word
    return True, len(bound)


def analyze(case, archived, complete):
    name, identity = case
    design = import_module(name)
    family, law, draw = identity
    logs, assessments, bindings = [], [], []
    original = study.comparison.protected
    compile_policy = study.controller

    def protect(panel, task, regime, seed, count, collect):
        def capture(trials, capability):
            gather = trials.gather

            def observe(actor, resets, stage):
                complete = gather(actor, resets, stage)
                if stage == 'archive':
                    logs.append((trials.world.interface.fallback, study.fitted.histories(complete)))
                elif stage == 'independent_repair_assessment':
                    assessments.append(study.fitted.histories(complete))
                return complete

            with patch.object(trials, 'gather', observe):
                return collect(trials, capability)

        return original(panel, task, regime, seed, count, capture)

    def controller(fit, commands, reference, mapping=None):
        if mapping is not None:
            bindings.append(mapping)
        return compile_policy(fit, commands, reference, mapping)

    with patch.object(study.comparison, 'protected', protect), patch.object(study, 'controller', controller):
        verified = study.evaluate_on(design, identity)
    (fallback, source), = logs
    counts = Counter((word, command) for word, command, _ in decisions(source, fallback))
    temporal = Counter((word, command, age) for word, command, age in decisions(source, fallback))
    output = []
    for outcome, episodes in zip(verified, assessments, strict=True):
        arm = outcome['arm']
        previous = archived[family, law, draw, arm]
        if any(str(value) != previous[key] for key, value in outcome.items()):
            raise ValueError('the support diagnostic must preserve the complete verified comparison result')
        mapping = bindings[0] if outcome['rebound'] else {}
        decisions_made = [(word, command, age) for word, command, age in decisions(episodes, fallback) if command != KEEP]
        mapped = [(mapping.get(word, word), command, age) for word, command, age in decisions_made]
        row = dict(family=family, law=law, draw=draw, arm=arm, rebound=outcome['rebound'],
                   measured_gain=outcome['tested_gain'], released_gain=outcome['offered_gain'],
                   moves=len(decisions_made), mapped_moves=sum(word in mapping for word, _, _ in decisions_made),
                   unseen_raw=sum(counts[word, command] == 0 for word, command, _ in decisions_made),
                   unseen_archived=sum(counts[word, command] == 0 for word, command, _ in mapped),
                   rare_archived=sum(counts[word, command] < RARE for word, command, _ in mapped),
                   unseen_archived_at_age=sum(temporal[word, command, age] == 0 for word, command, age in mapped))
        if complete:
            horizon = design.FAMILIES[family].horizon
            floor = design.FAMILIES[family].baseline
            width = design.ceiling(family, law) - floor
            histories = [complete_history(words, commands, fallback, horizon) for words, commands, _ in episodes]
            contexts = [count for supported, count in histories if supported]
            gains = [(value - floor) / width for _, _, value in episodes]
            outside_gain = sum(gain for gain, (supported, _) in zip(gains, histories, strict=True) if not supported) / len(gains)
            row.update(full_paths=len(histories), impossible_under_logger=len(histories) - len(contexts),
                       early_retreats=sum(fallback in commands[:horizon - 1] for _, commands, _ in episodes),
                       mean_independent_assignments=mean(contexts) if contexts else None,
                       gain_on_impossible_paths=outside_gain, gain_on_possible_paths=mean(gains) - outside_gain)
        output.append(row)
    return output


def run(output, workers, complete):
    archived = {(row['family'], row['law'], int(row['draw']), row['arm']): row for row in read_csv(SIGNED)}
    cases = [case for case in study.cases(FIRST, DRAWS) if case[1][1] == 'observation']
    if complete:
        cases = [case for case in cases if case[1][0] in PURE_RECODING]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(partial(analyze, archived=archived, complete=complete), cases) for row in group]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--complete', action='store_true')
    args = parser.parse_args()
    run(**vars(args))
