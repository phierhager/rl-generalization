"""Run protected procurement fits with learned readout, motion and terminal payoffs."""

import argparse
from dataclasses import dataclass
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_json
from wide_transfer import checked_inventory_effects as motion
from wide_transfer import checked_inventory_policy as controller
from wide_transfer import checked_inventory_readout as readout
from wide_transfer import first_disagreement_comparison as scope
from wide_transfer import history_return_live_development as live
from wide_transfer import local_scope_checked_state as negative
from wide_transfer import procurement_directed_evidence as acquisition
from wide_transfer import procurement_terminal_evidence as terminal

SCOUT, TARGET, TEST = 16, 8, 48
ARMS = ('direct', 'complete_projection', 'direction_scope', 'direction_scope_raw', 'set_valued_scope', 'set_valued_scope_raw', 'set_valued_scope_displaced')
KEEP = terminal.KEEP


@dataclass(frozen=True)
class Fit:
    actor: live.DeadlineController
    discovery: list
    recorded: list
    model: motion.KnownEffects | None
    figures: dict


def end_stocks(episodes, model):
    assessment = []
    for words, commands, payoff in episodes:
        active = [(decoded, command) for word, command in zip(words[:-1], commands, strict=True)
                  if (decoded := model.layout.decode(word)) is not None]
        if any(word != model.layout.idle and model.layout.decode(word) is None for word in words[:-1]):
            continue
        if any(before.phase != index % model.layout.phases for index, (before, _) in enumerate(active)):
            continue
        endpoints = []
        consistent = True
        following = [entry[0] for entry in active[1:]] + [None]
        for (prior, command), successor in zip(active, following, strict=True):
            options = model.next_states(prior.context, prior.phase, command, prior.stock, prior.budget, KEEP)
            if prior.phase+1 == model.layout.phases:
                stocks = {state for state, _ in options}
                if len(stocks) == 1:
                    endpoints.append((prior.context, next(iter(stocks))))
            elif successor is None or successor.context != prior.context:
                consistent = False
            elif options and (successor.stock, successor.budget) not in options:
                consistent = False
        if not consistent:
            continue
        if active and len(endpoints)*model.layout.phases == len(active):
            value = terminal.task.LOTS*(payoff-terminal.task.QuotaProcurement.baseline)/terminal.CAP
            assessment.append((endpoints, value))
    return assessment


def evidence_scope(layout, source, commands, arm):
    if arm == 'direct':
        active = tuple(a for a in commands if a != KEEP)
        first, last = (motion.fragments(motion.recorded(layout, half, active))
                       for half in (source[:len(source)//2],source[len(source)//2:]))
        masks = motion.direct_scope(first,last)
        allowed = motion.possible_effects(layout)
        effects = {key: tuple(effect for index,effect in enumerate(allowed) if mask >> index & 1)
                   for key, mask in masks.items()}
        return motion.KnownEffects(layout,active,effects),dict(projected_roles=0,total_roles=len(effects))
    return motion.identify(layout, source, commands, KEEP, complete=arm == 'complete_projection',
                           set_valued=arm.startswith('set_valued_scope'))


def propose_targets(feasible, history, seed):
    goals = acquisition.fit_choices(history)
    result = {}
    if len(goals):
        rng = Random(seed)
        for profile, alternatives in feasible.items():
            counts = np.bincount(goals[:,profile],minlength=terminal.task.SUPPLIES)
            maxima, best = [], -1
            for candidate in sorted(alternatives):
                value = sum(counts[i] for i, amount in enumerate(candidate) if amount >= 2) if min(candidate) >= 1 else 0
                if value >= best:
                    if value > best:
                        maxima = []
                    maxima.append(candidate)
                    best = value
            result[profile] = rng.choice(maxima)
    return result


def learn(trials, capability, arm, seed):
    fallback = trials.world.interface.fallback
    commands = tuple(sorted(set(capability.allowed_commands)-{fallback}))
    scout = live.DeadlineController(terminal.explore.Repeated(commands,fallback,f'{seed}:commands'))
    source = live.histories(trials.gather(scout,SCOUT,'shared_discovery'))
    charts = readout.layouts(source[:SCOUT//2],source[SCOUT//2:],KEEP)
    model, evidence = evidence_scope(charts[0],source,commands,arm) if len(charts)==1 else (None,{})
    if model is None:
        repeated = live.histories(trials.gather(scout, TARGET, 'scope_declined_repeat'))
        reference = live.DeadlineController(terminal.panel.reference(trials.world))
        return Fit(reference, source, [*source, *repeated], None, dict(identified=False, learned_payoff=0, **evidence))
    profiles = sorted({r.context for words, pressed,_ in source
                       for word in words[:-1] if (r:=model.layout.decode(word)) is not None})
    current = controller.InventoryPlans(model,KEEP)
    feasible = current.starts(profiles)
    history = end_stocks(source,model)
    usable = len(history)
    acquisition_log = list(source)
    for step in range(TARGET):
        candidates = propose_targets(feasible,history,f'{seed}:target:{step}')
        actor = scout
        if candidates and len(history) >= 2:
            actor = live.DeadlineController(controller.InventoryPolicy(current,candidates,fallback))
        records = live.histories(trials.gather(actor,1,'checked_composition'))
        if len(records)!=1:
            raise ValueError('each learned protected composition must complete')
        acquisition_log.extend(records)
        history += end_stocks(records,model)
    vocabulary = {word for words, _,_ in source for word in words} if arm.endswith('_raw') else None
    restraint = seen_pairs(acquisition_log) if arm.endswith('_displaced') else None
    certified = controller.InventoryPlans(model, KEEP, vocabulary, familiar=restraint)
    feasible = certified.starts(profiles)
    if history:
        fitted = terminal.FeasiblePayoff(None,history,monotone=True,binary=False,feasible_stocks=feasible)
        proposed = fitted.plan()
    else:
        proposed = dict(selected=[certified.empty]*len(profiles),min_gain=0.)
    targets = dict(zip(profiles,map(tuple,proposed['selected']),strict=True))
    actor = live.DeadlineController(controller.InventoryPolicy(certified, targets, fallback))
    figures = dict(identified=True, learned_payoff=usable, final_payoff=len(history), **evidence,
                   feasible_stocks=sum(len(stocks) for stocks in feasible.values()), bound=proposed['min_gain'])
    return Fit(actor, source, acquisition_log, model, figures)


def evaluate(law, draw):
    seed = f'disclosed-inventory-composition:{law}:{draw}'
    reports, common = [], None
    for arm in ARMS:
        def fit(trials, capability):
            return learn(trials, capability, arm, seed)
        fitted, charged = scope.protected(terminal.panel, terminal.task.BUNDLES, law, f'{seed}:fit', SCOUT+TARGET, fit)
        if common is not None and fitted.discovery != common:
            raise ValueError('all arms must receive the same discovery log')
        common = fitted.discovery
        actor, model = fitted.actor, fitted.model
        novel = fully_novel = 0.
        contradicted = 0
        def validate(trials, _):
            return trials.gather(actor, TEST, 'independent_protected_assessment')
        assessed,tests = scope.protected(terminal.panel,terminal.task.BUNDLES,law,f'{seed}:assessment',TEST,validate)
        logs = live.histories(assessed)
        gain = mean((value-terminal.task.QuotaProcurement.baseline)/terminal.CAP for _,_,value in logs)
        if model is not None:
            decisions = sum(len(actions) for _, actions, _ in logs)
            actions = [(word, command) for words, pressed, _ in logs
                       for word, command in zip(words[:-1], pressed, strict=True)
                       if command in model.commands and model.layout.decode(word) is not None]
            novel = novel_fraction(actions, fitted.discovery, decisions)
            fully_novel = novel_fraction(actions, fitted.recorded, decisions)
            for trial,_ in assessed:
                context = actor.representation.start(trial.observation)
                for _, command, outcome in trial.trace:
                    if not outcome.done:
                        context = actor.representation.advance(context,command,outcome.observation)
                contradicted += context.contradicted
        losses = sum(value < terminal.task.QuotaProcurement.baseline for _,_,value in logs)
        exposure = (dict() if model is None else exact_exposure(fitted, law))
        reports.append(dict(law=law,draw=draw,arm=arm,fit_charge=charged,test_charge=tests,
                            gain=gain, novel_decision_fraction=novel, fully_novel_decision_fraction=fully_novel,
                            protected_contradictions=contradicted, protected_losses=losses, **fitted.figures, **exposure))
    return reports


def seen_pairs(episodes):
    return frozenset((word, command) for words, pressed, _ in episodes
                     for word, command in zip(words[:-1], pressed, strict=True))


def novel_fraction(active_pairs, episodes, counts):
    familiar = seen_pairs(episodes)
    return sum(pair not in familiar for pair in active_pairs) / counts


def exact_exposure(fitted, law):
    """Compute benign first visits and retain the single-pair ambiguity they imply."""
    actor = fitted.actor
    familiar = seen_pairs(fitted.recorded)
    active = unknown = 0
    pairs = Counter()
    for profile in range(terminal.PROFILES):
        stock, budget = terminal.EMPTY, terminal.task.BUDGET
        idle = terminal.task.QuotaProcurement.offset if law == 'observation' else 0
        context = actor.representation.start((idle,))
        last = KEEP
        chosen = set()
        exposed = False
        for slot in range(terminal.task.SLOTS):
            word = terminal.encode(profile, slot, stock, budget, law)
            context = actor.representation.advance(context, last, (word,))
            if context.contradicted:
                raise ValueError('a checked plan contradicts the disclosed assessment path')
            last = actor.action(context,2)
            stock,budget = terminal.step(stock,budget,profile,slot,last,law)
            if last != KEEP:
                exposed = True
                if (word,last) not in familiar:
                    chosen.add((word,last))
        active += exposed
        unknown += bool(chosen)
        pairs.update(chosen)
    def first_visit(count):
        return 1.-(1.-count/terminal.PROFILES)**terminal.task.LOTS
    exposed = first_visit(active)
    greatest = first_visit(max(pairs.values(), default=0))
    return dict(episode_exposure=exposed, unseen_pair_count=len(pairs),
                any_unseen_episode=first_visit(unknown),
                worst_single_pair_conditional=greatest/exposed if exposed else None)


def control_cases():
    controls = (
        (negative.support.design, negative.support.design.tasks.CHANNEL, 'observation'),
        (negative.panel, negative.panel.tasks.SNAP, 'dynamics'),
    )
    result = []
    for panel, family, law in controls:
        seed = f'disclosed-inventory-scope-control:{family}:{law}'
        def sample(trials, capability):
            fallback = trials.world.interface.fallback
            commands = tuple(sorted(set(capability.allowed_commands)-{fallback}))
            scout = live.DeadlineController(terminal.explore.Repeated(commands, fallback, seed))
            return live.histories(trials.gather(scout, SCOUT, 'negative_control'))
        records, charged = scope.protected(panel, family, law, f'{seed}:fit', SCOUT, sample)
        charts = readout.layouts(records[:SCOUT//2],records[SCOUT//2:],KEEP)
        result.append(dict(family=family, law=law, charge=charged, readout_candidates=len(charts)))
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replicates', type=int, default=1)
    cli.add_argument('--first-draw', type=int, default=0)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    result = [row for law,draw in product(('stationary','dynamics','objective','observation'),range(args.first_draw, args.first_draw + args.replicates))
              for row in evaluate(law,draw)]
    write_json(args.output,dict(fits=result, controls=control_cases()))
