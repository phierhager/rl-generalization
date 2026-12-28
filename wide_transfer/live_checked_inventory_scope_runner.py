"""Offer learned inventory plans to the existing gain and pressure service."""

from dataclasses import dataclass
from itertools import permutations
from unittest.mock import patch

import numpy as np

from wide_transfer import checked_inventory_effects as effects
from wide_transfer import checked_inventory_policy as control
from wide_transfer import checked_inventory_readout as chart
from wide_transfer import checked_inventory_repair as repair
from wide_transfer import checked_inventory_terminal_return as payoff
from wide_transfer import live_action_history_scope_runner as history
from wide_transfer import live_checked_state_scope_runner as parent
from wide_transfer.scope_monitor_tasks import KEEP

NAMESPACE = 'disclosed-live-inventory-proposal'
MODE = 'checked_inventory_offer'


@dataclass(frozen=True)
class InventoryOffer:
    target: dict
    plans: control.InventoryPlans


def candidate(features, weights, commands, reference, local):
    if isinstance(features, InventoryOffer):
        return control.InventoryPolicy(features.plans, features.target, reference.fallback)
    return parent.candidate(features,weights,commands,reference,local)


def packed(policy):
    plans, model = policy.plans, policy.plans.effects
    chart = model.layout
    layout = (chart.idle,chart.unit,chart.radix,chart.axes,chart.budget,chart.phases)
    effects = tuple(sorted(model.specific.items()))
    words = None if plans.vocabulary is None else tuple(sorted(plans.vocabulary))
    return MODE,layout,model.commands,effects,plans.reference,tuple(sorted(policy.targets.items())),words


def unpack(rule):
    _, layout, commands, effects_data, anchor, targets, words = rule
    observations = chart.Layout(*layout)
    effects_data = {tuple(key): tuple(map(tuple,values)) for key,values in effects_data}
    model = effects.KnownEffects(observations,tuple(commands),effects_data)
    plans = control.InventoryPlans(model,anchor,frozenset(words) if words is not None else None)
    return InventoryOffer({profile: tuple(target) for profile,target in targets},plans)


def executable(actor):
    if isinstance(actor.base,control.InventoryPolicy):
        return (((parent.learner.live.TAG,parent.learner.MODE,packed(actor.base)),()),)
    return parent.executable(actor)


def projected(rules):
    if not rules:
        return False
    tag, mode, payload = rules[0][0]
    return tag == parent.learner.live.TAG and mode == parent.learner.MODE and bool(payload) and payload[0] == MODE


def restore(underlying, reference, horizon, rules, *, evidence=False):
    if not projected(rules):
        return parent.restore(underlying,reference,horizon,rules,evidence=evidence)
    actor = candidate(unpack(rules[0][0][2]),None,None,reference,True)
    return parent.learner.live.DeadlineController(actor)


class Attempt(parent.Attempt):
    def __init__(self, lags, *, local, active, check_prior, permute_payoff):
        super().__init__(lags, local=local)
        self.inventory_archive = None
        self.active = active
        self.check_prior = check_prior
        self.permute_payoff = permute_payoff

    def admitted(self, learner, candidate, proof, ordinary, floor):
        super().admitted(learner, candidate, proof, ordinary, floor)
        if projected(candidate[2]):
            self.inventory_archive = unpack(candidate[2][0][0][2])

    def propose(self, trials, reference, commands, seed):
        self.floor, self.reference, self.horizon = trials.floor, reference, trials.span-1
        self.current_inventory = None
        prior = len(self.events)
        gather = trials.gather
        histories = []
        directed = 0
        inherited = False
        prior_payoff_checks = 0
        prior_payoff_passes = 0

        def fit_tape(actor, count, stage):
            nonlocal directed, inherited, prior_payoff_checks, prior_payoff_passes
            if stage == 'group_stage_scout':
                result = gather(actor, count, stage)
                histories.extend(parent.learner.live.histories(result))
                return result
            if stage != 'repeated_group_stage_fit' or not self.active or KEEP not in commands:
                return gather(actor,count,stage)
            old = self.inventory_archive.plans.effects if self.inventory_archive else None
            current = repair.rebind_model(old, histories, commands, KEEP) if old is not None and self.check_prior else None
            if current is None:
                current, inherited = repair.recognize(histories, commands, old, KEEP)
            else:
                inherited = True
            if current is None or not self.constant_reference(histories):
                return gather(actor,count,stage)
            self.current_inventory = current
            plans, feasible = payoff.reachable_plans(current, histories, KEEP)
            old_targets = (self.inventory_archive.target if self.check_prior and inherited and self.inventory_archive else {})
            can_reuse = bool(old_targets) and all(stock in feasible.get(profile, {}) for profile,stock in old_targets.items())
            candidates = [old_targets] if can_reuse else []
            if self.permute_payoff and can_reuse:
                for order in permutations(range(current.layout.axes)):
                    alternative = {profile: tuple(stock[index] for index in order) for profile,stock in old_targets.items()}
                    if alternative not in candidates and all(stock in feasible.get(profile, {})
                                                             for profile,stock in alternative.items()):
                        candidates.append(alternative)
            found = []
            for step in range(count):
                selected = actor
                terminal = payoff.records(histories, current, KEEP)
                if candidates:
                    old_actor = control.InventoryPolicy(plans,candidates[0],reference.fallback)
                    selected = parent.learner.live.DeadlineController(old_actor)
                    directed += 1
                elif len(terminal) >= payoff.MIN_ROWS:
                    model = payoff.Returns(feasible, terminal, trials.floor, plans.empty)
                    if model.extreme(np.zeros(len(model.keys))) is not None:
                        target = payoff.optimistic_targets(model, terminal, f'{seed}:checked-direction:{step}')
                        assigned = control.InventoryPolicy(plans,target,reference.fallback)
                        selected = parent.learner.live.DeadlineController(assigned)
                        directed += 1
                result = gather(selected,1,stage)
                if not result:
                    break
                if candidates:
                    prior_payoff_checks += 1
                    examined = result[0][1] >= trials.floor+.8*(1.-trials.floor)
                    prior_payoff_passes += examined
                    if not examined:
                        candidates.pop(0)
                found.extend(result)
                histories.extend(parent.learner.live.histories(result))
            return found

        with patch.object(trials,'gather',fit_tape):
            rule,status = super().propose(trials,reference,commands,seed)
        if len(self.events)>prior:
            self.events[-1].update(inventory_nominated=projected(rule), directed_inventory_trials=directed,
                                   reused_inventory_effects=inherited, inventory_payoff_checks=prior_payoff_checks,
                                   inventory_payoff_passes=prior_payoff_passes)
        return rule,status

    def constant_reference(self, data):
        reference = self.reference
        for words, actions, _ in data:
            if not actions:
                continue
            public = reference.representation.start((words[0],))
            for index,(command,word) in enumerate(zip(actions[:-1],words[1:-1],strict=True)):
                if reference.action(public,self.horizon-index) != KEEP:
                    return False
                public = reference.representation.advance(public,command,(word,))
        return True


def collect(panel, identity, arm, namespace=NAMESPACE):
    if arm == 'prior':
        with patch.object(parent, 'NAMESPACE', namespace):
            return parent.collect(panel,identity,parent.PRIMARY)
    learner, previous, trace_offers = parent.learner, parent.previous, []
    fit_action_history = previous.development.action_capacity
    attempt = None

    def new_attempt(lags, *, local):
        nonlocal attempt
        attempt = Attempt(lags,local=local,active=arm.endswith(('_active','_archive','_reassigned')),
                          check_prior=arm.endswith(('_archive','_reassigned')),permute_payoff=arm.endswith('_reassigned'))
        return attempt

    def fit(data, commands, task, law, horizon, vocabulary, *, labels):
        public, weights = fit_action_history(data,commands,task,law,horizon,vocabulary,labels=labels)
        fitted = None
        if KEEP in commands and not labels:
            words = frozenset(public.labels) if 'inventory_raw' in arm else None
            current = attempt.current_inventory
            fitted = payoff.nominate(data,commands,KEEP,attempt.floor,model=current,vocabulary=words)
            if fitted and not attempt.constant_reference(data):
                fitted = None
        trace_offers.append(dict(resets=len(data),inventory_fit=fitted is not None,score=fitted.lower if fitted else None))
        if fitted:
            return InventoryOffer(fitted.targets,fitted.plans), weights
        archived = attempt.state_archive
        old,reward=(archived.controller,archived.reward) if archived else (None,None)
        cyclic, successor, reused = parent.repair.fit(data,commands,horizon,old,reward)
        if cyclic is None:
            return public, weights
        return parent.Offer(cyclic,None,successor),cyclic.weights

    with (patch.multiple(learner,panel=panel,Candidate=candidate,Attempt=new_attempt,executable=executable,restore=restore),
          patch.object(learner.verified_guard.prior,'capacity',fit)):
        header,trace=learner.collect(identity,parent.replicated.FIXED, namespace)
    trace['inventory_offers']=trace_offers
    return header,trace
