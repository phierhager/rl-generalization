"""Compare candidate composition through checked groups on matched protected evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import observation_live_credit_development as live
from wide_transfer import observation_live_credit_transfer_external as external
from wide_transfer import observation_memory_lag_development as preceding
from wide_transfer import observed_report_structure as reports
from wide_transfer.discovery_reset_scope_study import available_scope
from wide_transfer.observation_live_credit_transfer_tasks import RESONANCE


CONTROL, WEIGHTED, GROUPED = ARMS = 'fresh_return_fit', 'screened_reward_credit', 'screened_report_groups'
NAMESPACE = 'disclosed-checked-report-group-completion'
ENGINEERING, DRAWS = 2293799, tuple(range(2293800, 2293824))
FIT, SCREEN, ASSESS = live.binding.CURRENT, live.binding.SCREEN, live.binding.ASSESS
MAX_CANDIDATES = 1_536
RESONANCE_DIAGNOSTIC = RESONANCE, 'observation'
protected = live.binding.comparison.protected


def encoding(data):
    return sha256(json.dumps(data, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def verify_scope(panel, family, law, seed):
    world = panel.Episodes(family, law, 0, seed)
    try:
        capability = world.pressure_capability()
        qualified = capability is not None and world.interface.can_preserve_retreat and available_scope(capability.catalogue)
        if world.spent or qualified != panel.FAMILIES[family].qualified:
            raise ValueError('verify the protected interface before collecting any evidence')
        return qualified
    finally:
        world.close()


def fit(panel, family, law, seed):
    def scout(trials, capability):
        reference = panel.reference(trials.world)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        actor = live.live.DeadlineController(live.binding.exploration.Repeated(commands, reference.fallback, f'{seed}:fit-policy'))
        episodes = tuple(live.live.histories(trials.gather(actor, FIT, 'shared_report_group_scout')))
        return episodes, commands, reference, trials.span - 1

    return protected(panel, family, law, f'{seed}:fit', FIT, scout)


def propose(history, commands, reference, horizon, floor, seed):
    fitted = live.model.fit_returns(history, commands, live.model.HISTORY, horizon)
    policy = live.restore(None, reference, horizon, live.base.rules(fitted, commands))
    positive = any(raw > floor for _, _, raw in history)
    candidates = {'fresh': policy}
    if positive:
        candidates['credit'] = live.restore(None, reference, horizon, live.weighted_rules(history, commands, horizon))
    structure = reports.infer(history)
    if structure is None:
        return candidates, None
    limit = MAX_CANDIDATES if positive else SCREEN // 2
    programs = reports.programs(structure, commands, f'{seed}:distinct-group-programs', limit)
    if not programs:
        return candidates, None
    if positive:
        ranking = reports.ranking(reports.decisions(history, structure), programs, floor)
        programs = (max(zip(ranking, programs, strict=True), key=lambda item: item[0])[1],)
    for index, (roles, actions) in enumerate(programs):
        actor = reports.GroupedPolicy(structure, roles, actions, reference)
        candidates[f'group_{index}'] = live.live.DeadlineController(actor)
    return candidates, structure


def screen(panel, family, law, seed, arm, candidates, floor):
    choices = ['fresh']
    if arm != CONTROL and 'credit' in candidates:
        choices.append('credit')
    groups = [name for name in candidates if name.startswith('group_')] if arm == GROUPED else []
    if groups and 'credit' not in choices:
        order = ['fresh'] * (SCREEN - len(groups)) + groups
    else:
        choices += groups
        order = choices * (SCREEN // len(choices))
    if len(order) != SCREEN:
        raise ValueError('each comparison needs the same number of protected nominations')
    Random(f'{seed}:screen-order').shuffle(order)

    def collect(trials, _capability):
        scores = {name: [] for name in dict.fromkeys(order)}
        for name in order:
            result = trials.sample(candidates[name], 'independent_report_group_screen')
            if result is None:
                raise ValueError('each candidate comparison needs a verified protected receipt')
            scores[name].append(result[1])
        return ({name: mean(values) for name, values in scores.items()},
                sum(value < floor for values in scores.values() for value in values))

    (measured, losses), charge = protected(panel, family, law, f'{seed}:screen', SCREEN, collect)
    margin = live.credit.ADVANTAGE * (1. - floor)
    selected = 'credit' if measured.get('credit', floor) - measured['fresh'] >= margin else 'fresh'
    if groups:
        best = max(groups, key=measured.__getitem__)
        if measured[best] - measured[selected] >= margin:
            selected = best
    accepted = measured[selected] >= floor + live.binding.SCREEN_GAIN * (1. - floor)
    return selected, accepted, measured, charge, losses


def compare(case):
    name, (family, law, draw) = case
    panel = import_module(name)
    seed = f'{NAMESPACE}:{family}:{draw}'
    common = dict(family=family, law=law, draw=draw)
    if not verify_scope(panel, family, law, f'{seed}:qualification'):
        return [dict(common, arm=arm, refused=True, fit_charge=0, screen_charge=0, assessment_charge=0) for arm in ARMS]
    (history, commands, reference, horizon), fit_charge = fit(panel, family, law, seed)
    floor, width = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    candidates, structure = propose(history, commands, reference, horizon, floor, seed)
    common.update(refused=False, fit_charge=fit_charge, fit_sha256=encoding(history), fit_resets=len(history),
                  above_reference_fit=sum(raw > floor for _, _, raw in history),
                  fit_raw_losses=sum(raw < floor for _, _, raw in history),
                  groups=len(structure.report_groups) if structure else 0, period=structure.period if structure else None,
                  report_partition=json.dumps(structure.report_groups) if structure else None)
    rows = []
    for arm in ARMS:
        selected, accepted, measured, screen_charge, screen_losses = screen(panel, family, law, seed, arm, candidates, floor)
        actor = candidates[selected] if accepted else live.live.DeadlineController(reference)

        def assess(trials, _capability):
            return tuple(raw for _, raw in trials.gather(actor, ASSESS, 'held_out_report_group_assessment'))

        payouts, assessment_charge = protected(panel, family, law, f'{seed}:assessment', ASSESS, assess)
        row = dict(common, arm=arm, selected=selected, accepted=accepted, candidates=len(measured),
                   measurements=json.dumps(measured, sort_keys=True), screen_charge=screen_charge, screen_raw_losses=screen_losses,
                   assessment_charge=assessment_charge, assessment_sha256=encoding(payouts),
                   gain=(mean(payouts)-floor)/width, raw_losses=sum(raw < floor for raw in payouts))
        grouped = sorted(label for label in measured if label.startswith('group_'))
        if grouped:
            best = max(grouped, key=measured.__getitem__)
            if accepted and selected == best:
                diagnostic, diagnostic_charge = payouts, 0
            else:
                actor = candidates[best]
                diagnostic, diagnostic_charge = protected(panel, family, law, f'{seed}:assessment', ASSESS, assess)
            row.update(group_diagnostic=best, group_diagnostic_gain=(mean(diagnostic)-floor)/width,
                       group_diagnostic_charge=diagnostic_charge, group_diagnostic_sha256=encoding(diagnostic),
                       group_diagnostic_losses=sum(raw < floor for raw in diagnostic))
        rows.append(row)
    return rows


def roster(draw, draws=1):
    yield from preceding.original.cases(draw, draws)
    for identity in range(draw, draw+draws):
        yield external.__name__, (*RESONANCE_DIAGNOSTIC, identity)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw', type=int, default=ENGINEERING)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, roster(args.draw)) for row in batch])
