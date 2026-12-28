"""Relearn the value of archived programs after independently recovering public stages."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_block_exploration_development as exploration
from wide_transfer import live_irreversible_public_block_development as service
from wide_transfer.scope_monitor_tasks import KEEP


blocks = service.blocks
PANELS = {
    blocks.credit.order.disclosed.FILTER: blocks.credit.panel,
    blocks.credit.order.disclosed.SOLITAIRE: blocks.credit.panel,
    blocks.earlier.DICTIONARY: blocks.earlier.additional,
    blocks.earlier.OH_HELL: blocks.earlier.additional,
}
DRAWS = range(2310500, 2310508)
LAWS = 'observation', 'objective', 'actions'
OLD_FIT, NEW_FIT, REVIEW, SCREEN, ASSESS = 36, 16, 18, 6, 16
FRESH, RECHECKED, CANDIDATE = ARMS = 'fresh_bank', 'screened_archive_slot', 'archive_slot_before_screen'


def run(panel, family, law, seed, count, actor_factory):
    def collect(trials, capability):
        reference = panel.reference(trials.world)
        commands = tuple(sorted(set(capability.allowed_commands) - {KEEP, reference.fallback}))
        actor = actor_factory(reference, commands)
        histories = service.live.histories(trials.gather(service.live.DeadlineController(actor), count, 'program_return'))
        return histories, commands

    return blocks.credit.protected.protected(panel, family, law, seed, count, collect)


def discover(panel, family, law, seed):
    (history, actions), charge = run(panel, family, law, f'{seed}:scouts', blocks.SCOUTS, lambda ref, _: ref)
    paths = tuple(tuple(map(blocks.credit.unwrap, words[:len(commands)])) for words, commands, _ in history)
    return blocks.infer(paths), actions, charge


def learn(panel, family, law, seed, block, actions, count):
    options = tuple(product(actions, repeat=1 + len(block.suffix)))

    def scout(reference, commands):
        if actions != commands:
            raise ValueError('program evidence requires the same protected command interface as the scouts')
        return exploration.ProgramScout(block, options, reference, f'{seed}:actions', shared=True)

    (history, _), spend = run(panel, family, law, f'{seed}:fit', count, scout)
    return service.fit_programs(block, history, actions), spend


def constant(block, program, reference):
    return exploration.ProgramScout(block, (program,), reference, 'constant-program', shared=True)


def score(panel, family, law, seed, count, block, plan):
    (history, _), spent = run(panel, family, law, seed, count, lambda ref, _: service.Policy(block, plan, ref))
    return mean(raw for _, _, raw in history), spent


def source_archive(panel, family, seed, lower):
    block, actions, charge = discover(panel, family, 'stationary', seed)
    if block is None or not 2 <= len(actions) <= 3:
        return block, actions, (), charge
    fitted, fit_charge = learn(panel, family, 'stationary', seed, block, actions, OLD_FIT)
    if fitted is None:
        return block, actions, (), charge + fit_charge
    _, bank, _ = fitted
    checked = []
    charge += fit_charge
    for program in bank:
        (history, _), spent = run(panel, family, 'stationary', f'{seed}:screen', SCREEN,
                                  lambda ref, _: constant(block, program, ref))
        checked.append((mean(raw for _, _, raw in history), program))
        charge += spent
    archive = tuple(program for value, program in sorted(checked, key=lambda item: (-item[0], item[1])) if value > lower)
    return block, actions, archive, charge


def review(panel, family, law, seed, block, actions, bank):
    def scout(reference, _):
        return exploration.ProgramScout(block, bank, reference, f'{seed}:actions', shared=False)

    (history, _), charge = run(panel, family, law, seed, REVIEW, scout)
    records = blocks.complete_programs(block, history, actions)
    if not records:
        return (), charge
    labels = sorted({label for visits, _ in records for label, _ in visits})
    indices = tuple(tuple(actions.index(action) for action in program) for program in bank)
    fields = {(label, program): np.r_[context, choice, .5 * np.outer(context, choice).ravel()]
              for label, context in zip(labels, np.eye(len(labels)), strict=True)
              for program, choice in zip(indices, np.eye(len(bank)), strict=True)}
    weights, _ = blocks.fit(records, fields)
    plan = tuple((label, bank[max(range(len(bank)), key=lambda index: fields[label, indices[index]] @ weights)])
                 for label in labels)
    return plan, charge


def compare(case):
    family, draw = case
    panel = PANELS[family]
    seed = f'disclosed-paired-program-transport:{family}:{draw}'
    floor = panel.FAMILIES[family].baseline
    old, prior_actions, archive, old_charge = source_archive(panel, family, f'{seed}:prior', floor + .05 * (1. - floor))
    result = []
    for law in LAWS:
        current = f'{seed}:{law}'
        block, actions, scout_charge = discover(panel, family, law, current)
        fit, spent = learn(panel, family, law, current, block, actions, NEW_FIT) if block and 2 <= len(actions) <= 3 else (None, 0)
        common = dict(family=family, law=law, draw=draw, archive_charge=old_charge, scout_charge=scout_charge,
                      fit_charge=spent, archived=len(archive), current_stage_checked=block is not None)
        if fit is None:
            result.extend(dict(common, arm=arm, fitting_declined=True) for arm in ARMS)
            continue
        labels, fresh_bank, best = fit
        provisional = tuple((label, fresh_bank[index]) for label, index in zip(labels, best, strict=True))
        compatible = old is not None and len(old.suffix) == len(block.suffix) and prior_actions == actions
        alternate = next((program for program in archive if program not in fresh_bank), None) if compatible else None
        archive_bank = (*fresh_bank[:-1], alternate) if alternate is not None else fresh_bank

        def measure(label, count, plan):
            return score(panel, family, law, f'{current}:{label}', count, block, plan)

        fresh, fresh_cost = review(panel, family, law, f'{current}:review', block, actions, fresh_bank)
        reused, reuse_cost = (review(panel, family, law, f'{current}:review', block, actions, archive_bank)
                              if alternate is not None else (fresh, fresh_cost))
        reference_value, first = measure('screen-0', SCREEN, provisional)
        fresh_value, second_fresh = measure('screen-1', SCREEN, fresh or provisional)
        archive_value, second_archive = (measure('screen-1', SCREEN, reused or provisional) if alternate is not None
                                         else (fresh_value, second_fresh))
        margin = .02 * (1. - floor)
        accept_fresh = bool(fresh) and fresh_value - reference_value >= margin
        accept_archive = bool(reused) and archive_value - reference_value >= margin
        for arm, plan, accepted, review_charge, screen_charge in (
            (FRESH, fresh if accept_fresh else provisional, accept_fresh, fresh_cost, first + second_fresh),
            (RECHECKED, reused if accept_archive else provisional, accept_archive, reuse_cost, first + second_archive),
            (CANDIDATE, reused or provisional, False, reuse_cost, 0),
        ):
            value, charged = measure('assessment', ASSESS, plan)
            uses_archive = alternate is not None and any(program == alternate for _, program in plan)
            result.append(dict(common, arm=arm, fitting_declined=False, archive_offered=alternate is not None,
                               screen_accepted=accepted, archive_used=uses_archive, review_charge=review_charge,
                               screen_charge=screen_charge, assessment_charge=charged,
                               gain=(value-floor)/(panel.ceiling(family, law)-floor)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cases = product(PANELS, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(compare, cases) for row in rows])
