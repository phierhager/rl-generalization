"""Bound fresh gain when a representation forgets the events that identify a decision."""

import argparse
from fractions import Fraction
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
    for capacity in CAPACITIES:
        eligible = [row for row in rows if row['capacity']==capacity]
        maximum = max(eligible,key=lambda row:row['offered_upper'])
        print(capacity, maximum['booked'],maximum['offered_gain'],maximum['offered_upper'])
