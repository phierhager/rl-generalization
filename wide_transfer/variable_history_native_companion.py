"""Fill the Native Pig novelty gap with a separate frozen native evaluation."""

from contextlib import contextmanager
from importlib import import_module
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import variable_history_native_companion_tasks as tasks
from wide_transfer import variable_history_transfer_external as original
from wide_transfer.envelope_panel import Family, OUTSIDE


TASKS, REFUSAL, NOMINATIONS = tasks.TASKS, tasks.REFUSAL, tasks.NOMINATIONS
FAMILIES = {name: Family(model.horizon, model.baseline, name != REFUSAL) for name, model in TASKS.items()}
BASE = 'variable-history-native-companion'
ROOT, runner, template, witnesses = original.ROOT, original.study, original.template, original.witnesses
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
PANEL_REPORT = 'wide_transfer/variable-history-transfer-external-verification.json'
SHARDS, DRAWS, ENGINEERING = 8, tuple(range(2231000, 2231512)), 2230999
SOURCES = (
    'WIDE_TRANSFER_VARIABLE_HISTORY_NATIVE_COMPANION.md',
    'WIDE_TRANSFER_VARIABLE_HISTORY_NOVELTY.md',
    '.github/workflows/wide-transfer-variable-history-native-companion.yml',
    'wide_transfer/variable_history_native_companion.py',
    'wide_transfer/variable_history_native_companion_tasks.py',
    f'wide_transfer/{BASE}-headroom.csv', PANEL_REPORT,
)
reference, witness = template.reference, template.witness


class Episodes(template.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return witnesses.LAWS if FAMILIES[family].qualified else OUTSIDE


def ceiling(family, _law):
    return TASKS[family].ceiling


def manifest():
    report = read_json(ROOT / PANEL_REPORT)
    previous = original.lock()
    if (report['registration'] != previous or (report['shards'], report['matched_draws']) != (240, 15360)
            or report['byte_exact'] != report['histories']):
        raise ValueError('authenticate and report the completed main assessment before this companion')
    return dict(earlier_panel=previous, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the companion environment or previously frozen learner changed')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('choose a registered companion law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def verdict(cells):
    portfolio = runner.portfolio
    expected = {(family, law, arm) for family in FAMILIES for law in regimes(family) for arm in runner.ARMS}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('report every registered companion cell')
    selected = [row for row in cells if row['arm'] == portfolio.PRIMARY and row['family'] == tasks.NATIVE]
    ordinary = [row for row in selected if row['law'] in portfolio.prior.prior.REGIMES]
    adverse = [row for row in selected if row['law'] not in portfolio.prior.prior.REGIMES]
    stationary = next(row for row in ordinary if row['law'] == 'stationary')
    nomination = next(row for row in ordinary if row['law'] == NOMINATIONS[tasks.NATIVE])
    event_only = next(row for row in cells if row['family'] == tasks.NATIVE and row['law'] == nomination['law']
                      and row['arm'] == portfolio.EVENT)
    gates = dict(
        early_joint_80=nomination['early_joint_80'],
        late_joint_80=all(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
        preservation=all(min(row['sampled_lift'], row['final_lift'], row['cumulative_lift'],
                             row['sequence_preservation'], row['sequence_drag']) >= -.05 for row in ordinary),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in selected),
        adverse_decline=all(row['adverse_active_upper'] <= .05 for row in adverse),
        stationary_alarm=stationary['alarm_upper'] <= .05,
        scope=all(row['scope_failures'] == row['paid_losses'] == 0 for row in selected),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05
                    for row in cells if row['family'] == REFUSAL),
    )
    return dict(gates=gates, passed=all(gates.values()),
                early_joint_80=int(nomination['early_joint_80']), early_joint_90=int(nomination['early_joint_90']),
                late_joint_80=sum(row['sampled_joint_80'] and row['final_joint_80'] for row in ordinary),
                late_joint_90=sum(row['sampled_joint_90'] and row['final_joint_90'] for row in ordinary),
                event_increment=event_only['event_final_active'] >= .25 * event_only['draws']
                and min(event_only['sampled_lift'], event_only['final_lift']) >= .05,
                signal_increment=nomination['signal_final_active'] >= .25 * nomination['draws']
                and min(nomination['sampled_lift_vs_event'], nomination['sequence_preservation']) >= .05)


@contextmanager
def registration(design):
    with runner.registration(design), patch.object(runner.harness, 'verdict', verdict):
        yield


study = SimpleNamespace(ARMS=runner.ARMS, SHARDS=SHARDS, DRAWS=DRAWS, ENGINEERING=ENGINEERING,
                        harness=runner.harness, registration=registration, evaluate_case=runner.evaluate_case)


def preflight(output: Path):
    with patch.multiple(template, TASKS=TASKS, FAMILIES=FAMILIES):
        template.check_protection()
    write_csv(output, witnesses.headroom(import_module(__name__)))


if __name__ == '__main__':
    with patch.object(runner.prior, 'registration', registration):
        runner.prior.main()
