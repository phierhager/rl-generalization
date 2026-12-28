"""Compare current inventory repair with and without an inspected motion archive."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_json
from wide_transfer import checked_inventory_effects as motion
from wide_transfer import checked_inventory_policy as control
from wide_transfer import checked_inventory_readout as readout
from wide_transfer import first_disagreement_comparison as scope
from wide_transfer import history_return_live_development as live
from wide_transfer import procurement_learned_scope_development as dev
from wide_transfer import procurement_terminal_evidence as data

START, RUNS, ASSESS = 8, 16, 48
MODES = 'cold', 'checked_archive'
KEEP = data.KEEP


def shape(layout):
    return layout.radix, layout.axes, layout.budget, layout.phases


def release_archive(old, layout, histories, commands):
    if layout is None or old.commands != tuple(action for action in commands if action != KEEP):
        return None
    if shape(old.layout) != shape(layout):
        return None
    half = len(histories)//2
    for fold in (histories[:half],histories[half:]):
        evidence = motion.recorded(layout,fold,old.commands)
        supported = 0
        for (profile,phase,index), _, before, after in evidence:
            forecast = old.next_states(profile,phase,old.commands[index],before.stock,before.budget, KEEP)
            if not forecast:
                continue
            supported += 1
            if (after.stock,after.budget) not in forecast:
                return None
        if not evidence or supported < .8*len(evidence):
            return None
    return motion.KnownEffects(layout, old.commands, old.specific)


def recognize(history, commands, archive):
    half = len(history)//2
    options = readout.layouts(history[:half],history[half:],KEEP)
    if len(options) != 1:
        return None, False
    chart, = options
    if archive is not None:
        warmed = release_archive(archive,chart,history,commands)
        if warmed is not None:
            return warmed, True
    model, _ = motion.identify(chart, history, commands, KEEP, complete=False, set_valued=True)
    return model, False


def choose_profiles(model, history):
    return sorted({item.context for words, commands, _ in history
                   for word in words[:-1] if (item:=model.layout.decode(word)) is not None})


def recognize_and_plan(history, commands, archive):
    model, reused = recognize(history,commands,archive)
    if model is None:
        return None, {}, False
    policies = control.InventoryPlans(model, KEEP)
    feasible = policies.starts(choose_profiles(model, history))
    return policies, feasible, reused


def repair(trials, capability, seed, *, archive):
    fallback = trials.world.interface.fallback
    commands = tuple(sorted(set(capability.allowed_commands)-{fallback}))
    repeated = live.DeadlineController(data.explore.Repeated(commands,fallback,f'{seed}:commands'))
    records = live.histories(trials.gather(repeated,START,'common_repair'))
    common = tuple(records)
    plan, feasible, warm = recognize_and_plan(records, commands, archive.model if archive else None)
    valid = [] if plan is None else dev.end_stocks(records,plan.effects)
    proposed_steps = 0
    for t in range(START,RUNS):
        actor = repeated
        if plan is not None and len(valid) >= 2:
            if archive is not None and warm and proposed_steps == 0:
                targets = {profile: target for profile,target in archive.actor.base.targets.items()
                           if target in feasible.get(profile,{})}
            else:
                targets = dev.propose_targets(feasible,valid,f'{seed}:repair:{t}')
            if targets:
                actor = live.DeadlineController(control.InventoryPolicy(plan,targets,fallback))
                proposed_steps += 1
        raw = live.histories(trials.gather(actor,1,'directed_repair'))
        if len(raw)!=1:
            raise ValueError('the protected repair must complete all trajectories')
        records.extend(raw)
        if plan is not None:
            valid.extend(dev.end_stocks(raw,plan.effects))
    if not valid:
        plan, feasible, warm = recognize_and_plan(records,commands,archive.model if archive else None)
        if plan is not None:
            valid = dev.end_stocks(records, plan.effects)
    if not valid:
        actor = live.DeadlineController(data.panel.reference(trials.world))
        bound = 0.
    else:
        model = data.FeasiblePayoff(None,valid,monotone=True,binary=False,feasible_stocks=feasible)
        score = model.plan()
        targets = dict(zip(sorted(feasible), map(tuple,score['selected']),strict=True))
        actor = live.DeadlineController(control.InventoryPolicy(plan,targets,fallback))
        bound = score['min_gain']
    return actor, common, dict(reused=warm,directed_trials=proposed_steps,stock_return_records=len(valid),gain_bound=bound)


def run(replicates):
    rows = []
    for draw in range(replicates):
        prior_seed = f'disclosed-inventory-composition:stationary:{draw}'
        def qualify(trials, capability):
            return dev.learn(trials,capability,'set_valued_scope',prior_seed)
        archive, _ = scope.protected(data.panel,data.task.BUNDLES,'stationary',f'{prior_seed}:fit',dev.SCOUT+dev.TARGET,qualify)
        for law in ('dynamics','objective','observation'):
            seed = f'disclosed-inventory-repair-new:{law}:{draw}'
            common = None
            for arm in MODES:
                def acquire(trials, capability):
                    return repair(trials,capability,seed,archive=archive if arm==MODES[1] else None)

                (actor, shared, info), cost = scope.protected(data.panel,data.task.BUNDLES,law,f'{seed}:fit',RUNS,acquire)
                if common is not None and common != shared:
                    raise ValueError('the two repair arms must share the initial protected histories')
                common = shared
                def assess(trials, _):
                    return [raw for _, raw in trials.gather(actor,ASSESS,'fresh_recertification')]
                returns, overhead = scope.protected(data.panel,data.task.BUNDLES,law,f'{seed}:audit',ASSESS,assess)
                rows.append(dict(draw=draw,law=law,arm=arm,fit_cost=cost,audit_cost=overhead,
                                 gain=mean((raw-data.task.QuotaProcurement.baseline)/data.CAP for raw in returns),
                                 protected_losses=sum(raw < data.task.QuotaProcurement.baseline for raw in returns),**info))
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replicates',type=int,default=2)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    write_json(args.output,run(args.replicates))
