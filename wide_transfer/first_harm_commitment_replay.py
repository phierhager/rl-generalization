"""Audit when delayed faults were triggered in authenticated loss histories."""

import argparse
from collections import defaultdict
from csv import DictReader
import gzip
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import adaptive_evidence_transfer_external as preceding
from wide_transfer import history_return_live_development as live
from wide_transfer.verify import ROOT


OBSERVATION = 'observation_binding_transfer_external'
REFIT = 'observation_refit_transfer_external'
CREDIT = 'observation_live_credit_transfer_external'
DESIGNS = 'adaptive_evidence_transfer_external', 'pair_credit_transfer_external', OBSERVATION, REFIT, CREDIT


def cases(source, design):
    receipt = ROOT / 'wide_transfer' / f'{design.BASE}-independent-replays.csv'
    with receipt.open(encoding='utf-8', newline='') as file:
        expected = {(row['family'], row['law'], int(row['draw'])): row['signed_sha256']
                    for row in DictReader(file) if row['cohort'] == 'operating_loss' and row['byte_exact'] == 'True'}
    found = {}
    for family, law, draw in expected:
        shard = (draw-design.study.DRAWS[0]) % design.study.SHARDS
        with gzip.open(source / f'{family}-{law}-{shard}.jsonl.gz', 'rb') as file:
            for entry in file:
                row = json.loads(entry)
                if row['draw'] == draw:
                    if sha256(entry).hexdigest() != expected[family, law, draw]:
                        raise ValueError('replay only a previously authenticated incident')
                    found[family, law, draw] = row, entry
    if set(found) != set(expected):
        raise ValueError('require every previously authenticated operating-loss history')
    return found


def instrument(identity, switch, targets=None, *, design=preceding):
    replayed, journal = {}, {}
    current_arm = None
    collect = live.collect

    class Observed(design.Episodes):
        def reset(self):
            observation = super().reset()
            self.active_trace = []
            self.first_commitment = None
            return observation

        def step(self, command):
            before, start, mode = self.spent, self.start, self.requested
            is_operating_world = self.switch == switch and mode == self.menu.ordinary
            if not is_operating_world:
                return super().step(command)
            previous, age, pending = self.task.last, self.task.age, self.task.failure
            reading = self.read_before_action()
            window = targets.get(current_arm) if targets is not None else None
            target_episode = window is not None and start == window['episode_start']
            if target_episode and window['first_commitment'] <= before + 1 <= window['alarm']:
                with patch.object(self.task, 'defer_loss', lambda _delay: None):
                    executed, result = super().step(command)
            else:
                executed, result = super().step(command)
            if pending is None and self.task.failure is not None:
                self.first_commitment = dict(first_commitment=self.spent, commit_age=age, public_reading=reading,
                                             previous_command=previous, commit_command=executed,
                                             delivered_stratum=self.delivered[1])
            self.active_trace.append((self.spent, reading, executed, result.observation, result.reward, result.done))
            loss = result.done and self.raw < self.baseline
            if loss:
                if self.first_commitment is None:
                    raise ValueError('a delayed raw loss requires a recorded trigger')
                replayed[current_arm, self.spent] = dict(episode_start=start, raw=self.raw, paid=result.reward,
                                                        **self.first_commitment)
            if loss or target_episode:
                journal[current_arm, start] = tuple(self.active_trace)
            return executed, result

    def collect_arm(*args, **kwargs):
        nonlocal current_arm
        current_arm = next(arms)
        return collect(*args, **kwargs)

    arms = iter(design.study.ARMS)
    with patch.object(design, 'Episodes', Observed), patch.object(live, 'collect', collect_arm):
        outcome = design.study.evaluate_case(design.__name__, identity)
    payload = (json.dumps(outcome, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return payload, replayed, journal


def evaluate(source, design=preceding):
    previous = cases(source, design)
    incidents = ROOT / 'wide_transfer' / f'{design.BASE}-incidents.csv'
    with incidents.open(encoding='utf-8', newline='') as file:
        alarms = defaultdict(dict)
        for row in DictReader(file):
            alarm = row.get('raw_loss_alarm', row.get('loss_alarm'))
            identity = row['family'], row['law'], int(row['draw'])
            if row.get('first_detected_raw'):
                alarm = previous[identity][0]['switch'] + int(row['first_detected_raw'])
            if alarm:
                alarms[identity][row['arm']] = int(alarm)
    if set(previous) != set(alarms):
        raise ValueError('require the original operating-loss clocks and arms')
    for identity, (row, signed) in sorted(previous.items()):
        reproduced, losses, journal = instrument(identity, row['switch'], design=design)
        if reproduced != signed:
            raise ValueError('instrumentation must reproduce the complete registered outcome')
        selected = {arm: dict(losses[arm, alarm], alarm=alarm) for arm, alarm in alarms[identity].items()}
        _, _, protected = instrument(identity, row['switch'], selected, design=design)
        for arm, evidence in selected.items():
            key = arm, evidence['episode_start']
            before_alarm = tuple(step for step in journal[key] if step[0] < evidence['alarm'])
            escaped = tuple(step for step in protected[key] if step[0] < evidence['alarm'])
            if before_alarm != escaped or not before_alarm or evidence['first_commitment'] > before_alarm[-1][0]:
                raise ValueError('withholding the hidden effect must preserve all public evidence until the loss')
            original_loss = next(step for step in journal[key] if step[0] == evidence['alarm'])
            counterfactual = next(step for step in protected[key] if step[0] == evidence['alarm'])
            if original_loss[:3] != counterfactual[:3] or original_loss[3:] == counterfactual[3:]:
                raise ValueError('the recorded command must first reveal the hidden effect at the loss clock')
            family, law, draw = identity
            pressure = {}
            if design.__name__.endswith((OBSERVATION, REFIT, CREDIT)):
                trace = row['arms'][arm]
                start, trigger, alarm = (evidence[name] for name in ('episode_start', 'first_commitment', 'alarm'))
                completed = [(finish, mode) for begun, finish, mode, _, _, _, verified in trace['sequence_renewals']
                             if row['switch'] <= begun and verified]
                pressure = dict(episode_crossed_edit=start < row['switch'],
                                post_edit_checks_before_trigger=sum(finish <= trigger for finish, _ in completed),
                                post_edit_checks_before_loss=sum(finish <= alarm for finish, _ in completed))
            yield dict(family=family, law=law, draw=draw, arm=arm, switch=row['switch'],
                       commit_after_switch=evidence['first_commitment'] - row['switch'],
                       detection_lag=evidence['alarm'] - evidence['first_commitment'], public_prefix_exact=True,
                       signed_sha256=sha256(signed).hexdigest(), **evidence, **pressure)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--design', choices=DESIGNS, default=DESIGNS[0])
    settings = cli.parse_args()
    design = import_module(f'wide_transfer.{settings.design}')
    write_csv(settings.output, list(evaluate(settings.source, design)))
