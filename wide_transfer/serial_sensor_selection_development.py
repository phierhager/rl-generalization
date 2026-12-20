"""Compare report-frequency ranking with payoff evidence when two sensors look alike."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import directed_serial_evidence_development as prior
from wide_transfer.scope_monitor_tasks import FAST, KEEP


NAMESPACE = 'disclosed-serial-sensor-selection'
RESERVED, DRAWS = 2328999, range(2329000, 2329016)
LAWS = 'first_sensor', 'second_sensor', 'independent_reward'
RATE, PAYOFF = ARMS = 'rank_report_rate', 'compare_complete_policies'
SCOUT, FIT, SCREEN, ASSESS = 16, 24, 16, 24
serial = prior.serial


class TwoSensors(prior.later.tasks.FrequencySwitching):
    def __init__(self, *args, target, **kwargs):
        self.target = target
        super().__init__(*args, **kwargs)

    def initialize(self):
        super().initialize()
        self.other_modes = [self.rng.getrandbits(1) for _ in self.modes]
        self.other_starts = [self.rng.randrange(self.cycle) for _ in self.starts]
        self.other_slips = [self.rng.random() for _ in self.events]
        self.unrelated = [self.rng.getrandbits(1) for _ in self.modes]
        self.other_phase = self.other_starts[0]

    def update(self, command, regime, active):
        lot, time = divmod(self.age, self.period)
        _, missing, grade = self.events[self.age]
        credit = self.credit
        super().update(command, regime, active)
        if self.target is None and time == self.deadlines[lot]:
            self.credit = credit + grade * (command == self.labels[self.unrelated[lot]])
        slip = self.other_slips[self.age]
        perturbation = int(slip > 1. - self.shift / 2.) - int(slip < self.shift / 2.)
        self.other_phase = (self.other_phase + self.speed(self.other_modes[lot], 'stationary') + perturbation) % self.cycle
        if time == self.period - 1 and lot + 1 < self.lots:
            self.other_phase = self.other_starts[lot + 1]
            return
        if command in (KEEP, FAST) and missing >= self.dropout and not self.bound:
            actual = self.target if self.target is not None else KEEP
            phase = self.phase if command == actual else self.other_phase
            self.report = 1 + int(phase >= self.cycle // 2)
        else:
            self.report = 0


def device(law):
    family = prior.FREQUENCY
    target = dict(zip(LAWS, (KEEP, FAST, None), strict=True))[law]

    def episodes(_, __, switch, seed):
        class Sensor(TwoSensors):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs, target=target)

        with patch.object(prior.later, 'TASKS', {**prior.later.TASKS, family: Sensor}):
            return prior.later.Episodes(family, 'stationary', switch, seed)

    return SimpleNamespace(Episodes=episodes, ceiling=lambda *_: 1.)


def sensor_menu(tapes, commands):
    def lift(rates, action, choices):
        return rates[action] - min(rates.values()) if set(rates) == set(choices) else 0.

    with patch.object(serial, 'probe_advantage', lift):
        layout = serial.infer(tapes[::2], commands)
        if layout is None:
            return ()
        folds = [serial.batches(tapes[index::2], layout.reset) for index in (0, 1)]
        strengths = {command: min(serial.checked_layout(fold, replace(layout, probe=command), commands) for fold in folds)
                     for command in commands}
    return tuple(replace(layout, probe=action) for action in sorted(strengths, key=strengths.get, reverse=True)
                 if strengths[action] >= serial.MIN_PROBE_ADVANTAGE)


def compare(identity):
    law, draw = identity
    family = prior.FREQUENCY
    panel = device(law)
    seed = f'{NAMESPACE}:{law}:{draw}'

    def collect(stage, count, actor):
        data, commands, charge, invalid = serial.evidence.gather(panel, family, law, f'{seed}:{stage}', count, actor)
        if invalid or len(data) != count:
            raise ValueError('sensor selection needs complete protected return evidence')
        return [(tuple(map(serial.unwrap, words)), actions, reward) for words, actions, reward in data], commands, charge

    def factory(layout, rule):
        return lambda _, fallback: serial.Actor(layout, fallback, *rule)

    tape, commands, scouting = collect('scout', SCOUT, lambda allowed, fallback: serial.evidence.Uniform(
        allowed, fallback, f'{seed}:actions'))
    menu = sensor_menu(tape, commands)
    info = dict(law=law, draw=draw, sensors=len(menu), scout=scouting)
    if len(menu) != 2:
        return [dict(info, arm=arm, gain=0., selected=False) for arm in ARMS]

    observed = []
    for arm, layouts in zip(ARMS, (menu[:1], menu), strict=True):
        schools, fitting, screening = [], 0, 0
        validation_count = SCREEN // (2 * len(layouts))
        for layout in layouts:
            logs, allowed, bill = collect(f'fit:{layout.probe}', FIT // len(layouts), lambda names, fallback:
                                         prior.Directed(layout, fallback, names, f'{seed}:fit:{layout.probe}'))
            if commands != allowed:
                raise ValueError('sensing alternatives must expose the same allowed actions')
            fitting += bill
            labels, rule, _ = prior.learn(logs, commands, layout)
            if labels is None:
                raise ValueError('adding a sensor left the checked layout')
            constant = 'constant', labels
            options = constant, rule if rule is not None else constant
            tested = [collect(f'screen:{layout.probe}:{ix}', validation_count, factory(layout, policy))
                      for ix, policy in enumerate(options)]
            screening += sum(result[2] for result in tested)
            outcomes = [[row[-1] for row in result[0]] for result in tested]
            differences = [b - a for a, b in zip(*outcomes, strict=True)]
            passed = rule is not None and mean(differences) >= .20 and min(differences) >= .05
            winner = 1 if passed else 0
            schools.append((mean(outcomes[winner]), layout, options[winner], passed))
        score, layout, policy, selected = max(schools, key=lambda result: (result[3], result[0]))
        tested, _, cost = collect('assessment', ASSESS, factory(layout, policy))
        baseline = prior.later.FAMILIES[family].baseline
        scale = (1. - baseline) / (prior.later.ceiling(family, 'stationary') - baseline)
        observed.append(dict(info, arm=arm, probe=layout.probe, selected=selected, measured=score,
                             gain=mean(row[-1] for row in tested) * scale, fitting=fitting,
                             screening=screening, assessment=cost))
    if any(observed[0][key] != observed[1][key] for key in ('fitting', 'screening')):
        raise ValueError('report ranking and outcome selection must pay the same fitting and screen costs')
    return observed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    identities = product(LAWS, (RESERVED,) if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, identities) for row in group])
