"""Optimize protected tests over a finite set of observationally aliased state updates."""

import argparse
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv


HORIZON = 9
WORLDS = tuple((pair, offset, toggle) for pair in combinations(range(3),2) for offset in range(2) for toggle in pair)
MOVES = 0, 1, 2, 3  # The last move leaves the latch unchanged and earns no credit.
DEAD = 4


def next_state(state, parity, move):
    """Track the register and mistake count of every still-payable hypothesis."""
    following = []
    for code, (commands, offset, toggle) in zip(state, WORLDS, strict=True):
        if code==DEAD:
            following.append(DEAD)
            continue
        register, errors = divmod(code,2)
        wanted = commands[parity ^ register ^ offset]
        misses = errors+(move!=wanted)
        following.append(DEAD if misses>1 else 2*(register^(move==toggle))+misses)
    return tuple(following)


def graph(horizon):
    current = ((0,)*len(WORLDS),)
    layers = []
    for _ in range(horizon):
        indexes, choices = {}, []
        for state in current:
            successors = []
            for parity, move in product(range(2),MOVES):
                following = next_state(state,parity,move)
                successors.append(indexes.setdefault(following,len(indexes)))
            choices.append((successors[:len(MOVES)],successors[len(MOVES):]))
        layers.append(choices)
        current = tuple(indexes)
    masks = []
    for state in current:
        correct = sum(1<<i for i,code in enumerate(state) if code!=DEAD and code%2==0)
        one_miss = sum(1<<i for i,code in enumerate(state) if code%2==1)
        masks.append((correct,one_miss))
    return layers,masks


def optimize(layers, values):
    """Choose an action after the current parity arrives, before later parities."""
    for choices in reversed(layers):
        values = np.array([np.maximum.reduce(values[first])+np.maximum.reduce(values[second])
                           for first,second in choices],dtype=object)
    return values[0]


def assess(horizon=HORIZON, max_probes=8):
    layers, outcomes = graph(horizon)
    full = (1<<len(WORLDS))-1
    subsets = np.arange(full+1)
    counts = np.array([selected.bit_count() for selected in range(full+1)],dtype=object)
    cases = [(subsets & exact, subsets & one_miss, subsets & (full ^ (exact|one_miss)))
             for exact,one_miss in outcomes]
    direct = optimize(layers, np.array([horizon*counts[exact]+(horizon-1)*counts[one_miss]
                                       for exact,one_miss,_ in cases],dtype=object))
    pair_bound = max(Fraction(direct[(1<<i)|(1<<j)], 2*horizon*2**horizon)
                     for i,j in combinations(range(len(WORLDS)),2))
    positive = np.zeros(full+1,dtype=object)
    binary_gain, graded_gain = direct,direct
    binary_singleton = graded_singleton = counts*(counts==1)
    divisor, paths = horizon*2**horizon,2**horizon
    for k in range(max_probes+1):
        bound = Fraction(positive[full],len(WORLDS)*paths**k)
        gain_binary = Fraction(binary_gain[full],len(WORLDS)*divisor*paths**k)
        gain_graded = Fraction(graded_gain[full],len(WORLDS)*divisor*paths**k)
        if not 0 <= bound <= 1 or not 0 <= gain_binary <= gain_graded <= 1:
            raise ValueError('invalid protected-query optimum')
        yield dict(horizon=horizon, worlds=len(WORLDS), queries=k,
                   best_positive=float(bound), best_positive_exact=str(bound),
                   best_binary_terminal_gain=float(gain_binary), best_binary_exact=str(gain_binary),
                   best_graded_terminal_gain=float(gain_graded), best_graded_exact=str(gain_graded),
                   max_uniform_pair_gain=float(pair_bound),
                   best_binary_singleton=float(Fraction(binary_singleton[full], len(WORLDS)*paths**k)),
                   best_graded_singleton=float(Fraction(graded_singleton[full], len(WORLDS)*paths**k)))
        if k==max_probes:
            break
        positive = optimize(layers,np.array([(counts[exact]+counts[one_miss])*paths**k+positive[fail]
                                             for exact,one_miss,fail in cases],dtype=object))
        binary_gain = optimize(layers,np.array([binary_gain[exact|one_miss]+binary_gain[fail]
                                                for exact,one_miss,fail in cases],dtype=object))
        graded_gain = optimize(layers,np.array([graded_gain[exact]+graded_gain[one_miss]+graded_gain[fail]
                                                for exact,one_miss,fail in cases],dtype=object))
        binary_singleton = optimize(layers,np.array([binary_singleton[exact|one_miss]+binary_singleton[fail]
                                                     for exact,one_miss,fail in cases],dtype=object))
        graded_singleton = optimize(layers,np.array([graded_singleton[exact]+graded_singleton[one_miss]+graded_singleton[fail]
                                                     for exact,one_miss,fail in cases],dtype=object))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--budget',type=int,default=8)
    cli.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    write_csv(args.output,list(assess(max_probes=args.budget)))
