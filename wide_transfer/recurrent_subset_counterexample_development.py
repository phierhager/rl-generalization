"""Reuse authenticated pressure failures to prune sets of recurrent rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recurrent_intervention_development as source
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_entry_development import compare
from wide_transfer.recurrent_rule_subset_development import PRESSURE, SCREEN_RESETS, shortlist
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1840160, 1840166)


def screen(family, law, seed, rules, *, reuse):
    world = source.tasks.Episodes(family, law, 0, f'rule-subset-screen:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        faults, choices = [], []
        candidates = effects = pruned = 0
        for size in range(len(rules), 0, -1):
            for subset in combinations(rules, size):
                candidates += 1
                policy = DeadlineController(source.Feedback(world.interface.fallback, subset, visible=True))
                if reuse and any(follows(policy, trajectory) for trajectory in faults):
                    pruned += 1
                    continue
                values = []
                for mode, index in product((*PRESSURE, None), range(SCREEN_RESETS)):
                    world.forced = mode
                    world.set_assay_mode(None)
                    label = f'subset-stress:{seed}:{mode}:{index}' if mode is not None else f'subset-ordinary:{seed}:{index}'
                    world.task.resets.seed(label)
                    trace = protected_trial(checked, policy, world.baseline, checked.spent + world.interface.horizon + 1)
                    if mode is not None and (world.task.control_pressure, world.task.repair_pressure) != mode:
                        raise ValueError('the recorded counterexample must come from the selected protected mode')
                    if world.raw < world.baseline:
                        faults.append(trace)
                        effects += 1
                        break
                    if mode is None:
                        values.append(world.raw)
                else:
                    if mean(values) > world.baseline:
                        choices.append((mean(values), subset))
            if choices:
                break
        chosen = max(choices)[1] if choices else ()
        return chosen, dict(screen_charge=checked.spent, variants=candidates, rejected_at_pressure=effects,
                            pruned=pruned, screen_positive=len(choices))
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    rules, fit = source.learn(family, law, seed)
    direct, diagnostics = shortlist(family, law, seed, rules)
    options = [('complete_direct', direct, dict(diagnostics, pruned=0))]
    for name, reuse in (('largest_first', False), ('reuse_failures', True)):
        candidate, diagnostics = screen(family, law, seed, rules, reuse=reuse)
        options.append((name, candidate, diagnostics))
    return [dict(family=family, law=law, draw=draw, arm=name, selected_rules=len(candidate), **fit, **diagnostics,
                 **compare(family, law, seed, candidate, source.Feedback, None))
            for name, candidate, diagnostics in options]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    families = [family for family, spec in source.tasks.FAMILIES.items() if spec.qualified]
    identities = product(families, ('dynamics', 'aliased', 'misdirected'), DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(case, identities) for row in batch]
    write_csv(args.output, rows)
