"""Compare isolated contextual effects around the reference and a screened incumbent."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import lease_retention_panel, recurrent_option_panel
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.recurrent_option_learning import ANY, FIT_BLOCKS, MIN_GAIN, RULE_LIMIT, SCREEN_RESETS
from wide_transfer.recurrent_option_learning import checked_reset, control, discover, pressures, propose, screen
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1842520, 1842528)
FITTING_BUDGET = 18_000
PANELS = (lease_retention_panel, recurrent_option_panel)
ARMS = ('frozen', 'reference_context', 'incumbent_context')


def edits(world, reader, reference, capability, keys, options, parent, deadline, floor, score, seed, *, rule_limit=RULE_LIMIT):
    """Rank changes by the lower of two fold contrasts with their common parent."""
    cap = world.interface.horizon + 1
    ordinary = capability.catalogue.ordinary
    assignments = tuple(product(keys, options))
    samples = defaultdict(list)
    rounds = min(FIT_BLOCKS, (deadline - reader.spent) // (cap * (len(assignments) + 1)))
    if not assignments or rounds < 4:
        return (), 'complete'
    rng = Random(f'recurrent-residual-order:{seed}')
    default = control(reference, world.interface.horizon, parent, evidence=True)
    policies = {item: control(reference, world.interface.horizon, (item, *parent), evidence=True)
                for item in assignments}
    policies[None] = default
    plans = [None, *assignments]
    for block in range(rounds):
        rng.shuffle(plans)
        for item in plans:
            _, value, _, valid = checked_reset(world, reader, policies[item], ordinary, floor, score)
            if not valid:
                return (), 'mode_mismatch'
            samples[item, block % 2].append(value)
    parent_gain = [mean(samples[None, fold]) for fold in (0, 1)]
    ranking = []
    for item in assignments:
        measured = [samples[item, fold] for fold in (0, 1)]
        margin = min(mean(values) - base for values, base in zip(measured, parent_gain, strict=True))
        if margin >= MIN_GAIN and all(min(values) >= floor for values in measured):
            ranking.append((margin, item))
    selected = []
    for _, (key, commands) in sorted(ranking, reverse=True):
        if all(other[1] != key[1] for other, _ in selected):
            selected.append((key, commands))
        if len(selected) == rule_limit:
            break
    return tuple(selected), 'complete'


def propose_with_edits(world, reference, capability, deadline, seed, floor, score, *, incumbent, context_selector=None,
                       rule_limit=RULE_LIMIT):
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    original, cap = reader.spent, world.interface.horizon + 1
    keys, alternatives = discover(world, reference, capability, deadline, floor, score)
    options = tuple((command,) for command in alternatives)
    pairs = tuple((a, b) for a, b in product(alternatives, repeat=2) if a != b)
    globals_ = [(f'global-{index}', ((ANY, sequence),)) for index, sequence in enumerate((*options, *pairs))]
    stage_budget = (deadline - reader.spent) // 3
    transcripts = []

    def remember(trial):
        value = score(trial)
        transcripts.append((trial, value))
        return value

    screen_score = score if context_selector is None else remember
    candidates, status = screen(world, reader, reference, capability, globals_, reader.spent + stage_budget, floor, screen_score)
    start = reader.spent
    log = dict(start=original, global_charge=start-original, feature_count=len(keys), global_positive=len(candidates))
    if status != 'complete':
        return (), status, dict(log, fit_charge=0, scope_charge=0, rules=0)
    parent = candidates[0][2] if incumbent and candidates else ()
    if parent and context_selector is not None:
        old = set(keys)
        keys = context_selector(keys, control(reference, world.interface.horizon, parent, evidence=True), transcripts, floor)
        log.update(feature_count=len(keys), new_contexts=len(set(keys)-old))
    reserve = len(pressures(capability)) * SCREEN_RESETS * cap * 3
    fitted, status = edits(world, reader, reference, capability, keys, options, parent, deadline-reserve, floor, score, seed,
                           rule_limit=rule_limit)
    charged = reader.spent
    proposals = [(*fitted[:count], *parent) for count in dict.fromkeys((len(fitted), len(fitted)//2, 1))
                 if count > 0 and fitted]
    accepted = ()
    if status == 'complete':
        bank = [(f'contextual-{index}', rules) for index, rules in enumerate(proposals)]
        accepted, status = screen(world, reader, reference, capability, bank, deadline, floor, score)
    return tuple(sorted((*candidates, *accepted), reverse=True)), status, dict(
        log, fit_charge=charged-start, scope_charge=reader.spent-charged, rules=len(fitted),
        tested_parent='incumbent' if parent else 'reference')


def case(task):
    panel_index, family, law, draw = task
    builds = (propose, partial(propose_with_edits, incumbent=False), partial(propose_with_edits, incumbent=True))
    return [dict(arm=arm, **assess((family, law, draw), build=builder, fit_limit=FITTING_BUDGET,
                                  panel=PANELS[panel_index])) for arm, builder in zip(ARMS, builds, strict=True)]


def report(output, workers):
    tasks = [(index, family, law, draw) for index, panel in enumerate(PANELS)
             for family, spec in panel.FAMILIES.items() if spec.qualified
             for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(case, tasks, chunksize=2) for row in group]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
