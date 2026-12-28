"""Measure the effects of replacing each commitment in an admitted escrow controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import readout_response_window as learner
from wide_transfer import readout_response_window_external_panel as design
from wide_transfer import readout_response_window_study as study
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


RESETS = 64
LAWS = 'stationary', 'dynamics', 'objective'
OPTIONS = {'admitted': (), 'earlier': (8,), 'later': (20,), 'both': (8, 20)}
SAMPLED = 0, 11, 31


class Substitute:
    def __init__(self, admitted, witness, stages):
        self.admitted, self.witness, self.stages = admitted, witness, stages
        self.fallback, self.guards, self.table = admitted.fallback, admitted.guards, admitted.table
        self.representation = self

    def start(self, observation):
        return self.admitted.representation.start(observation), self.witness.start(observation[0])

    def advance(self, state, action, observation):
        live, known = state
        return (self.admitted.representation.advance(live, action, observation),
                self.witness.advance(known, action, observation[0]))

    def action(self, state, remaining, abort=False):
        live, known = state
        if not abort and known[0] % self.witness.task.period in self.stages:
            return self.witness.action(known, remaining)
        return self.admitted.action(live, remaining, abort)


def assess(law, draw, rule, stages):
    family = design.ESCROW
    world = design.Episodes(family, law, 0, f'disclosed-escrow-decision-attribution:{law}:{draw}')
    try:
        reference = DeadlineController(design.reference(world))
        controller = learner.control(reference, world.interface.horizon, rule, evidence=True)
        actor = DeadlineController(Substitute(controller,design.witness(world,law),stages))
        reader = CheckedTrials(EvidenceEpisodes(world,world.read_before_action))
        ordinary = world.pressure_capability().catalogue.ordinary
        raw = []
        for _ in range(RESETS):
            _, value, _, valid = authenticated_reset(world,reader,actor,ordinary,world.baseline,lambda _:world.raw)
            if not valid:
                raise ValueError('the diagnostic requires a fresh authenticated ordinary reset')
            raw.append(value)
        gain = (mean(raw)-world.baseline)/(design.ceiling(family,law)-world.baseline)
        return gain,sum(value<world.baseline for value in raw)
    finally:
        world.close()


def compare(identity):
    law, draw = identity
    raw = study.evaluate((design.ESCROW,law,draw),design.__name__)
    current = raw['arms'][learner.WINDOW]
    decision = live_at(current['timeline'],raw['clocks'][-1])
    if decision is None:
        return [dict(law=law,draw=draw,arm=name,active=False,resets=0,gain=None,losses=None)
                for name in OPTIONS]
    results = []
    for arm, stages in OPTIONS.items():
        gain,losses = assess(law,draw,decision[1],stages)
        results.append(dict(law=law,draw=draw,arm=arm,active=True,resets=RESETS,gain=gain,losses=losses))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        cohorts = list(pool.map(compare,product(LAWS,(design.DRAWS[i] for i in SAMPLED))))
    write_csv(args.output,[result for cohort in cohorts for result in cohort])
