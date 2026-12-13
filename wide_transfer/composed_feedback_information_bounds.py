"""Bound fresh gain when a representation forgets the events that identify a decision."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb, log, sqrt
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer.composed_feedback_external_tasks import CoupledBooking, optimize
from wide_transfer.guarded_transfer import OPERATIONAL


BOOKING_DRAWS, TAIL = 16384, .05
CAPACITIES = range(7,11)


def nested_bound():
    # Conditional on the issue/removal times, the requested bits are a permutation
    # of eight independent fair bits. The policy in this class never reads the bits.
    return sum(Fraction(credit*comb(8,credit),8*2**8) for credit in (7,8))


def issue_schedules(issued=0, requested=0, events=(), probability=Fraction(1)):
    """Integrate the issue/request schedule while discarding irrelevant time gaps."""
    if requested == 8:
        yield events, probability
        return
    if issued < 4 or issued == requested:
        yield from issue_schedules(issued+1,requested,(*events,True),probability)
        return
    if issued < 8:
        yield from issue_schedules(issued+1,requested,(*events,True),probability*Fraction(47,100))
        probability *= Fraction(53,100)
    yield from issue_schedules(issued,requested+1,(*events,False),probability)


def obligation_world_pair_bound():
    """Give both indistinguishable worlds equal weight and grant the full public schedule."""
    differences = Counter()
    for events, probability in issue_schedules():
        for bits in product((0,1),repeat=8):
            stack, queue, issued, distance = [], [], iter(bits), 0
            for issue in events:
                if issue:
                    bit = next(issued)
                    stack.append(bit)
                    queue.append(bit)
                else:
                    distance += stack.pop() != queue.pop(0)
            differences[distance] += probability / 2**8
    if sum(differences.values()) != 1:
        raise ValueError('the law-pair calculation needs the complete schedule distribution')
    upper = sum(probability*(Fraction(16-distance,16) if distance<=2 else Fraction(1,2))
                for distance, probability in differences.items())
    return upper


def booking_bounds():
    # Given capacity, request order reveals nothing about item attributes.
    # A controller without the preview can choose a subset but its labels are exchangeable.
    items = CoupledBooking.items
    radius = sqrt(log(len(CAPACITIES)*(items+1)/TAIL)/(2*BOOKING_DRAWS))
    for capacity in CAPACITIES:
        totals = [0.]*(items+1)
        rng = Random(f'composed-feedback:forgotten-preview:{capacity}')
        for _ in range(BOOKING_DRAWS):
            catalog = tuple((label,rng.randint(2,4),rng.randint(2,9)) for label in range(items))
            optimum,_ = optimize(catalog,capacity,'stationary')
            cost = gain = 0
            for count,(_,weight,value) in enumerate(catalog,1):
                cost += weight
                gain += value
                if cost<=capacity:
                    totals[count] += gain/optimum
        for count,total in enumerate(totals):
            raw = total/BOOKING_DRAWS
            yield dict(capacity=capacity,booked=count,draws=BOOKING_DRAWS,raw_gain=raw,
                       offered_gain=OPERATIONAL*raw,offered_upper=OPERATIONAL*min(1.,raw+radius))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    rows = list(booking_bounds())
    write_csv(args.output,rows)
    print(f'Nested obligations without issued bits allow raw gain at most {nested_bound()}.')
    print(f'With the full public schedule and unknown removal law, raw gain is at most {float(obligation_world_pair_bound()):.6f}.')
    for capacity in CAPACITIES:
        eligible = [row for row in rows if row['capacity']==capacity]
        maximum = max(eligible,key=lambda row:row['offered_upper'])
        print(capacity, maximum['booked'],maximum['offered_gain'],maximum['offered_upper'])
