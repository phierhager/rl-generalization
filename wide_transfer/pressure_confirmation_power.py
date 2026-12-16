"""Plan exact safety tests while leaving the registered recurrent-service scoring fixed."""

import argparse
from itertools import product
from pathlib import Path

from scipy.stats import binom

from confirmatory.study import write_csv
from wide_transfer.exposure_harm_power import pass_probability
from wide_transfer.recurrent_service_online import ARMS
from wide_transfer.recurrent_service_panel import PANEL
from wide_transfer.study import ALPHA_HARM
from wide_transfer.triggered_audit_transfer import PHASES


SIZE_GRID = (1536, 3072, 6144, 12288)
EXPOSURE = (1., .95, .85)
HARM = (.015, .02, .025, .03, .035, .04, .045)
CELL_TAIL = ALPHA_HARM / (6 * len(ARMS) * len(PHASES) * PANEL.qualifying)
CELL_TARGET = 1. - .20 / 6


def report(output):
    rows = []
    for draws, exposure, harm in product(SIZE_GRID, EXPOSURE, HARM):
        threshold = int(binom.ppf(CELL_TAIL, draws, .05))
        threshold -= binom.cdf(threshold, draws, .05) > CELL_TAIL
        chance = pass_probability(draws, exposure, harm, CELL_TAIL)
        rows.append(dict(draws=draws, exposure=exposure, true_harm=harm, tail=CELL_TAIL,
                         independent_case_pass=chance, six_cell_union_lower=max(0., 1.-6*(1.-chance)),
                         max_events_if_fully_exposed=threshold))
    for exposure, harm in product(EXPOSURE, (.02, .03, .04)):
        for draws in range(512, 32769, 128):
            chance = pass_probability(draws, exposure, harm, CELL_TAIL)
            if chance >= CELL_TARGET:
                rows.append(dict(draws=draws, exposure=exposure, true_harm=harm, tail=CELL_TAIL,
                                 independent_case_pass=chance, six_cell_union_lower=1.-6*(1.-chance),
                                 first_128_step_plan=True))
                break
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
