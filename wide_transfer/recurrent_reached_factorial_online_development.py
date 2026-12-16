"""Test joint contextual fitting after an unannounced switch in disclosed families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import recurrent_screen_evaluation as assessment
from wide_transfer.recurrent_failure_budget_receipts import verify
from wide_transfer.recurrent_global_screen import surveyed_proposal
from wide_transfer.recurrent_reached_factorial_development import ARMS, PANELS, fit
from wide_transfer.triggered_audit_transfer import PHASES


DRAWS = range(1843220, 1843228)
NAMESPACE = 'disclosed-reached-factorial-online'


def case(task):
    source, family, law, draw = task
    disclosed = PANELS[source]
    evaluation = assessment.Evaluation(NAMESPACE, disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes,
                                       disclosed.reference, disclosed.witness, disclosed.enforced_floor,
                                       disclosed.raw_return, disclosed.ceiling)
    builders = (surveyed_proposal, partial(fit, condition_on_reach=False), partial(fit, condition_on_reach=True))
    with patch.multiple(assessment, ARMS=ARMS, BUILDERS=dict(zip(ARMS, builders, strict=True))):
        result = evaluation.case(family, law, draw)
    reference = result['baseline']['value']
    world = evaluation.construct(family, law, result['switch'], f'verification:{family}:{law}:{draw}')
    try:
        capability = world.pressure_capability()
    finally:
        world.close()
    seed = f'{NAMESPACE}:{family}:{draw}'
    cap = disclosed.FAMILIES[family].horizon+1
    for arm, record in result['arms'].items():
        verify(record['receipt'], capability, reference, cap, seed, assessment.INTERVALS, True)
        for phase, clock in zip(PHASES, result['clocks'], strict=True):
            endpoint = record['scores'][phase]
            yield dict(family=family, law=law, draw=draw, phase=phase, arm=arm, clock=clock, switch=result['switch'],
                       gain=(endpoint['offered_value']-reference)/(result['ceiling']-reference),
                       operation=endpoint['operation'], active=endpoint['active'], exposed=endpoint['offered_disagreement'],
                       fresh_loss=endpoint['offered_harm'], live_loss=any(time <= clock for time in record['live_losses']),
                       paid_loss=record['paid'], **endpoint['stages'])


def materialize(task):
    return list(case(task))


def report(output, workers):
    roster = [(index, family, law, draw) for index, panel in enumerate(PANELS)
              for family, spec in panel.FAMILIES.items() if spec.qualified
              for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outcomes = [row for batch in pool.map(materialize, roster, chunksize=2) for row in batch]
    write_csv(output, outcomes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
