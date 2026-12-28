"""Challenge a scout selector with a controllable report after the last commitment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import protected_command_effect_scout_development as learner
from wide_transfer.live_report_group_external_tasks import FAST, IrregularOrderMotifs, MOTIF


DRAWS = range(2310840, 2310864)
LAW = 'stationary'
tasks, _ = learner.previous.panel.catalogue()


class LateDisplay(IrregularOrderMotifs):
    def initialize(self):
        super().initialize()
        self.last_commitment = max(self.targets)
        self.display = 0

    def update(self, command, regime, active):
        super().update(command, regime, active)
        if self.age > self.last_commitment and command == FAST:
            self.display ^= 1

    def observe(self, regime, active):
        if self.age > self.last_commitment:
            return self.coded(31+self.display, regime, active)
        return super().observe(regime, active)


def verify_nuisance(seed):
    ordinary, altered = (kind(seed, LAW) for kind in (IrregularOrderMotifs, LateDisplay))
    random = Random(seed)
    try:
        first = ordinary.reset(LAW, True, (0., 0.), (False, False))
        second = altered.reset(LAW, True, (0., 0.), (False, False))
        if first != second or ordinary.targets != altered.targets:
            raise ValueError('the nuisance must preserve the initial task and all commitments')
        for age in range(ordinary.horizon):
            command = random.choice(ordinary.actions)
            old_word, old_pay, old_done = ordinary.step(command, LAW, True)
            new_word, new_pay, new_done = altered.step(command, LAW, True)
            if ((age < altered.last_commitment and old_word != new_word)
                    or old_pay != new_pay or old_done != new_done):
                raise ValueError('the added display changed a decision observation or its reward')
            if old_done:
                return
        raise ValueError('the verification trajectory did not terminate')
    finally:
        ordinary.close()
        altered.close()


def compare(draw):
    verify_nuisance(f'disclosed-controlled-reply-nuisance:{draw}')
    rows = []
    for label, mechanism in (('unchanged', IrregularOrderMotifs), ('late_display', LateDisplay)):
        with patch.dict(tasks.TASKS, {MOTIF: mechanism}):
            rows.extend(dict(row, display=label) for row in learner.compare((MOTIF, LAW, draw)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, DRAWS) for row in group])
