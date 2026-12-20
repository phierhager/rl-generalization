"""Use checked motion to constrain an opaque, arbitrary relabeling of inventory observations."""

import argparse
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import first_disagreement_comparison as scope
from wide_transfer import history_return_live_development as live
from wide_transfer import procurement_learned_scope_development as before
from wide_transfer import procurement_terminal_evidence as task

KEEP = task.KEEP


def token_blocks(episodes, stages):
    counts = Counter(word for words, _, _ in episodes for word in words)
    idle = counts.most_common(1)[0][0]
    output=defaultdict(list)
    for words,commands,_ in episodes:
        active=[(word,command) for word,command in zip(words[:-1],commands,strict=True) if word!=idle]
        if not active or len(active)%stages:
            return idle,{}
        for start in range(0,len(active),stages):
            block=active[start:start+stages]
            output[block[0][0]].append(block)
    return idle,dict(output)


def binding(model, blocks, profile):
    chart = model.layout
    predicted, inverse = {}, {}
    for block in blocks:
        states = frozenset((((0,)*chart.axes, chart.budget),))
        for phase,(word,command) in enumerate(block):
            if len(states)!=1:
                return None
            (stock,budget), = states
            expected = (phase,stock,budget)
            if predicted.setdefault(word,expected)!=expected or inverse.setdefault(expected,word)!=word:
                return None
            if phase+1 < chart.phases:
                states = model.next_states(profile,phase,command,stock,budget,KEEP)
    return predicted


def schedule(actor, profile):
    model = actor.base.plans.effects
    plans = actor.base.plans
    target = actor.base.targets.get(profile)
    stock,budget = plans.empty,plans.layout.budget
    result=[]
    for phase in range(plans.layout.phases):
        available=plans.choices(profile,phase,stock,budget)
        choice=available.get(target,KEEP)
        result.append(choice)
        states = model.next_states(profile,phase,choice,stock,budget,KEEP)
        if len(states)!=1:
            return None
        (stock,budget), = states
    return tuple(result)


def align(fitted, fit, validation):
    actor,model = fitted.actor, fitted.model
    idle, scanned = token_blocks(fit,model.layout.phases)
    held_idle, held = token_blocks(validation,model.layout.phases)
    if idle != held_idle or not scanned or not held:
        return idle, (), {}
    groups = {root: scenes+held.get(root,[]) for root,scenes in scanned.items()}
    profiles = sorted(actor.base.targets)
    roots = sorted(groups)
    acceptable = {root:{p: binding(model,groups[root],p) for p in profiles} for root in roots}
    models = []
    for interpretation in permutations(profiles,len(roots)):
        gloss = {root: acceptable[root][profile] for root,profile in zip(roots,interpretation,strict=True)}
        if any(path is None for path in gloss.values()):
            continue
        if len(set.union(*(set(g) for g in gloss.values()))) != sum(map(len,gloss.values())):
            continue
        models.append(interpretation)
    decisions = {}
    for column,root in enumerate(roots):
        proposals={schedule(actor,item[column]) for item in models}
        if len(proposals)==1:
            candidate, = proposals
            if candidate is not None:
                decisions[root]=candidate
    return idle, tuple(models), decisions


class Policy:
    guards,table={},{}
    def __init__(self,idle,decisions,stages,encode,fallback):
        self.idle,self.decisions,self.stages,self.encode,self.fallback=idle,decisions,stages,encode,fallback
        self.representation=self
    def start(self,obs):
        return self.advance((-1,(),False),KEEP,obs)
    def advance(self,position,_action,obs):
        slot,plan,_=position
        word=self.encode(obs[0])
        if word==self.idle:
            return slot,plan,False
        slot=(slot+1)%self.stages
        return slot,self.decisions.get(word,()) if slot==0 else plan,True
    def action(self,position,_remaining,abort=False):
        slot,plan,live=position
        if abort:
            return self.fallback
        return plan[slot] if live and plan else KEEP
    def contradiction(self,_state,_command,_outcome):
        return False


def trial(draw):
    seed=f'disclosed-inventory-composition:stationary:{draw}'
    def build(trials,capability):
        return before.learn(trials,capability,'set_valued_scope',seed)
    fitted, _ = scope.protected(task.panel,task.task.BUNDLES,'stationary',f'{seed}:fit',before.SCOUT+before.TARGET,build)
    if fitted.model is None:
        raise ValueError('the disclosed archive must identify inventory')
    def scout(_, commands,fallback):
        return task.explore.Repeated(commands,fallback,f'{seed}:reuse')
    with patch.object(task.data,'panel',task.panel):
        (plain,_,_),_ = task.data.collect(task.task.BUNDLES,'stationary',f'{seed}:opaque-reuse',24,scout)
    codes=Random(f'{seed}:new-arbitrary-encoding').sample(range(100_000,3_000_000),4096)
    opaque=[(tuple(codes[w] for w in words),actions,raw) for words,actions,raw in plain]
    rows=[]
    for total in (4,8,16,24):
        idle, versions, choices = align(fitted,opaque[:total//2],opaque[total//2:total])
        def assess(trials,_):
            actor=live.DeadlineController(Policy(idle,choices,fitted.model.layout.phases,codes.__getitem__,trials.world.interface.fallback))
            return [raw for _,raw in trials.gather(actor,48,'rebound_history_audit')]
        if choices:
            returns,_=scope.protected(task.panel,task.task.BUNDLES,'stationary',f'{seed}:opaque-rebound-assess',48,assess)
            gain = mean((r-task.task.QuotaProcurement.baseline)/task.CAP for r in returns)
        else:
            gain = 0.
        rows.append(dict(draw=draw,repair_resets=total,maps=len(versions),covered_roots=len(choices),gain=gain))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--replicates',type=int,default=4)
    args=parser.parse_args()
    rows=[row for draw in range(args.replicates) for row in trial(draw)]
    write_json(args.output,rows)
