"""Diagnose composition after an opaque relabeling of all public procurement readings."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import first_disagreement_comparison as scope
from wide_transfer import history_return_live_development as live
from wide_transfer import procurement_terminal_evidence as data

from wide_transfer.checked_inventory_terminal_return import Returns

KEEP = data.KEEP


def time_blocks(episodes):
    counts = Counter(word for words, commands, _ in episodes for word in words[:-1])
    idle = counts.most_common(1)[0][0]
    if counts[idle] < .5*counts.total():
        return ()
    splits = [tuple((word,cmd) for word,cmd in zip(words[:-1],actions,strict=True) if word!=idle)
              for words,actions,_ in episodes]
    return idle,splits


def identify(episodes):
    charts=[]
    compact = time_blocks(episodes)
    if not compact:
        return None
    idle, paths = compact
    split=len(episodes)//2
    for size in range(2,11):
        if any(not p or len(p)%size for p in paths):
            continue
        fit={word for record in paths[:split] for word,_ in record[::size]}
        interior={word for record in paths for i,(word,_) in enumerate(record) if i%size}
        validations=[word in fit for record in paths[split:] for word,_ in record[::size]]
        if len(fit)>1 and not fit&interior and sum(validations)>=.9*len(validations):
            charts.append((size,tuple(sorted(fit))))
    if len(charts)!=1:
        return None
    (size,profiles),=charts
    return idle, size, profiles, paths


def learn(episodes, actions):
    chart=identify(episodes)
    if chart is None:
        return None
    idle, size, roots, paths=chart
    direct=defaultdict(set)
    terminal=defaultdict(set)
    values=[]
    for episode, path in zip(episodes,paths,strict=True):
        terms=[]
        for base in range(0,len(path),size):
            block=path[base:base+size]
            root=block[0][0]
            for (word,a),(after,_) in zip(block[:-1],block[1:],strict=True):
                direct[word,a].add(after)
            word,a=block[-1]
            terminal[word].add(a)
            terms.append((root,(word,a)))
        values.append((terms,episode[-1]))
    static={key:next(iter(nexts)) for key,nexts in direct.items() if len(nexts)==1}
    @lru_cache(maxsize=16_384)
    def plans(word, phase):
        known={}
        if phase==size-1:
            return {(word,cmd):(cmd,) for cmd in sorted(terminal[word])}
        for cmd in (KEEP,*[a for a in actions if a!=KEEP]):
            token=static.get((word,cmd))
            if token is not None:
                for output,tail in plans(token,phase+1).items():
                    known.setdefault(output,(cmd,*tail))
        return known

    feasible={root:plans(root,0) for root in roots if plans(root,0)}
    if not feasible:
        return None
    # Opaque keys cannot use coordinate-wise monotonicity.
    estimator=Returns(feasible,values,data.task.QuotaProcurement.baseline,(),monotone=False)
    chosen,lower=estimator.current_plan()
    if not chosen or lower<=0:
        return None
    return idle,size,{root:feasible[root][target] for root,target in chosen.items()},lower


class OpaquePolicy:
    table,guards={},{}
    def __init__(self,model,transform,fallback):
        self.idle,self.size,self.bank,_=model
        self.transform,self.fallback,self.representation=transform,fallback,self

    def start(self,obs):
        return self.advance((-1,(),False),KEEP,obs)

    def advance(self,prior,_action,obs):
        phase,path,_=prior
        word=self.transform(obs[0])
        if word==self.idle:
            return phase,path,False
        phase=(phase+1)%self.size
        if phase==0:
            path=self.bank.get(word,())
        if word is None:
            path=()
        return phase,path,True

    def action(self,state,_remaining,abort=False):
        if abort:
            return self.fallback
        phase,path,active=state
        return path[phase] if path and active else KEEP

    def contradiction(self,_state,_command,_outcome):
        return False


def measure(law,draw):
    seed=f'disclosed-opaque-procurement:{law}:{draw}'
    def scout(_,commands,fallback):
        return data.explore.Repeated(commands,fallback,f'{seed}:commands')
    with patch.object(data.data,'panel',data.panel):
        (episodes,commands,_),charge=data.data.collect(data.task.BUNDLES,law,f'{seed}:fit',96,scout)
    symbols=Random(f'{seed}:opaque').sample(range(1_000_000,10_000_000),data.task.QuotaProcurement.modulus)
    result=[]
    for budget,(label,transform) in product((16,48,96),(('integer',lambda x:x),('opaque',symbols.__getitem__))):
        opaque = [(tuple(map(transform, words)), pressed, payoff) for words, pressed, payoff in episodes[:budget]]
        canonical = {label: index for index, label in enumerate(dict.fromkeys(word for words, _, _ in opaque for word in words))}
        histories = [(tuple(map(canonical.__getitem__, words)), pressed, payoff) for words, pressed, payoff in opaque]
        nominee = learn(histories, commands)
        if nominee is None:
            result.append(dict(law=law,draw=draw,resets=budget,reading=label,gain=0.,lower=0.,fit=False))
            continue
        def assess(trials,capability):
            actor=live.DeadlineController(OpaquePolicy(nominee,lambda word: canonical.get(transform(word)),
                                                     trials.world.interface.fallback))
            return [y for _,y in trials.gather(actor,48,'fresh_opaque_assessment')]
        returns,_=scope.protected(data.panel,data.task.BUNDLES,law,f'{seed}:assessment',48,assess)
        result.append(dict(law=law,draw=draw,resets=budget,reading=label,fit=True,gain=mean(
            (raw-data.task.QuotaProcurement.baseline)/data.CAP for raw in returns),lower=nominee[-1]))
    for first, recoded in zip(result[::2], result[1::2], strict=True):
        if {k:v for k,v in first.items() if k != 'reading'} != {k:v for k,v in recoded.items() if k != 'reading'}:
            raise ValueError('matched arbitrary recodings must induce the same fitted controller and assessed gain')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--replicates',type=int,default=1)
    args=parser.parse_args()
    result=[]
    for law,draw in product(('stationary','objective','dynamics','observation'),range(args.replicates)):
        result.extend(measure(law,draw))
    write_json(args.output,result)
