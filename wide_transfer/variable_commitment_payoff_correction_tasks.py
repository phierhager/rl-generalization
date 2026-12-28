"""Correct the reward scale without changing the signed observation and action process."""

from math import isclose
from random import Random
from statistics import mean

from wide_transfer import variable_commitment_transfer_external_tasks as original
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


class NormalizedPayout:
    def step(self, command, regime, active):
        reading, payout, done = super().step(command, regime, active)
        if done and self.failure is None:
            payout = min(self.ceiling, self.baseline + PressureProcess.width * self.quality(regime, active))
        return reading, payout, done


class NativeCongestion(NormalizedPayout, original.NativeCongestion):
    pass


class ComponentPools(NormalizedPayout, original.ComponentPools):
    pass


REFUSAL = original.REFUSAL
TASKS = {original.NATIVE: NativeCongestion, original.PARTITION: ComponentPools, REFUSAL: ComponentPools}
NOMINATIONS = {family: law for family, law in original.NOMINATIONS.items() if family in TASKS}


def evaluate_program(task, law, commands):
    trace = [task.reset(law, True, (0., 0.), (False, False))]
    used = iter(commands)
    for _ in range(task.horizon - 1):
        command = next(used) if task.offered(task.state()) else KEEP
        reading, payout, done = task.step(command, law, True)
        trace.append(reading)
        if done:
            return trace, payout, task.quality(law, True)
    raise ValueError('check the complete original and corrected decision episodes')


def payout_check():
    for family in NOMINATIONS:
        old, corrected = original.TASKS[family], TASKS[family]
        for law in REGIMES:
            original_gains, corrected_gains = [], []
            for draw in range(64):
                seed = f'variable-payoff-unit-check:{family}:{law}:{draw}'
                commands = Random(seed).choices(original.COMMANDS, k=len(old.offers))
                old_trace, old_payout, old_quality = evaluate_program(old(seed, law), law, commands)
                path, payout, quality = evaluate_program(corrected(seed, law), law, commands)
                expected = corrected.baseline + PressureProcess.width * quality
                if path != old_trace or quality != old_quality or not isclose(payout, expected, abs_tol=1e-12):
                    raise ValueError('repair the terminal payout while preserving every observed transition')
                original_gains.append((old_payout - old.baseline) / PressureProcess.width)
                corrected_gains.append((payout - corrected.baseline) / PressureProcess.width)
            if not min(corrected_gains) < max(corrected_gains) or sum(corrected_gains) >= sum(original_gains):
                raise ValueError('verify a nondegenerate payoff distribution on the paired engineering programs')
            yield dict(family=family, law=law, programs=len(corrected_gains), old_mean=mean(original_gains),
                       corrected_mean=mean(corrected_gains), old_at_ceiling=sum(isclose(gain, 1.) for gain in original_gains),
                       corrected_at_ceiling=sum(isclose(gain, 1.) for gain in corrected_gains))
