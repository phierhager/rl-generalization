"""Qualify checked terminal discovery and repair on later-selected families."""

from contextlib import contextmanager
from importlib import import_module
from statistics import mean
from unittest.mock import patch

from wide_transfer import source_geometry_external_study as registered
from wide_transfer import source_geometry_portfolio as baseline
from wide_transfer import terminal_structure_portfolio as learner
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial


NAMESPACE = 'external-terminal-outcome-structure'
DRAWS, ENGINEERING = tuple(range(2038000, 2038512)), 2038999
SHARDS, ARMS = registered.SHARDS, registered.ARMS
TAIL = .00005
harness, cli = registered.harness, registered.cli
TERMINAL_STAGES = ('terminal_fits', 'terminal_releases', 'terminal_revalidation', 'terminal_reuse',
                   'terminal_screen_charge')
PREVIOUS_STAGES = registered.stages


def stages(attempts):
    counts = PREVIOUS_STAGES(attempts)
    counts.update(dict.fromkeys(TERMINAL_STAGES, 0))
    for attempt in attempts:
        fitted, rules = attempt['fitted'], attempt['rules']
        if 'terminal_model' in fitted:
            counts['terminal_fits'] += 1
            counts['terminal_screen_charge'] += fitted['terminal_screen']['charge']
        if rules and rules[0][0][1] == learner.MODE and attempt['approved']:
            counts['terminal_releases'] += 1
        if 'terminal_repair' in fitted:
            repair = fitted['terminal_repair']
            counts['terminal_revalidation'] += bool(repair['checks'])
            counts['terminal_reuse'] += bool(repair['reused'] and attempt['approved'])
    return counts


def live_assessment(record):
    history = record['arms'][registered.interface.PRIMARY]['receipt']
    switch, final = record['switch'], record['clocks'][1]
    exposed = any(switch <= end <= final and operated
                  for _, end, _, operated, _, _ in history['monitored'])
    harmful = any(switch <= end <= final for end in history['operational_losses'])
    if harmful and not exposed:
        raise ValueError('conditional operational harm requires an actual operational request')
    return dict(live_exposed=exposed, live_operational_loss=harmful,
                live_loss_any=any(end <= final for end in history['operational_losses']))


def compare(panel, identity):
    captured = []
    original = registered.window.Evaluation.case

    def capture(evaluator, *args):
        row = original(evaluator, *args)
        captured.append(row)
        return row

    with (patch.multiple(registered, baseline=baseline, learner=learner, stages=stages),
          patch.object(registered.window.Evaluation, 'case', capture)):
        result = registered.compare(panel, identity)
    if panel.families[identity[0]].qualified:
        for arm, record in zip(ARMS, captured, strict=True):
            result['arms'][arm].update(live_assessment(record))
    return result


def evaluate(identity, design):
    return compare(import_module(design).PANEL, identity)


def matrix(design, shards=SHARDS):
    with patch.object(registered, 'NAMESPACE', NAMESPACE):
        return registered.matrix(design, shards)


@contextmanager
def registration(design):
    with patch.multiple(registered, NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, evaluate=evaluate):
        with registered.registration(design):
            base_cell, base_verdict = harness.cell, harness.verdict

            def cell(rows, arm):
                result = base_cell(rows, arm)
                if not design.FAMILIES[result['family']].qualified:
                    return result
                summaries = [row['arms'][arm] for row in rows]
                exposed = sum(row['live_exposed'] for row in summaries)
                losses = sum(row['live_operational_loss'] for row in summaries)
                result.update(live_exposed=exposed, live_operational_losses=losses,
                              live_conditional_upper=upper_binomial(losses, exposed, TAIL) if exposed else None,
                              live_unconditional_upper=upper_binomial(sum(row['live_loss_any'] for row in summaries),
                                                                      len(rows), TAIL),
                              mean_terminal_screen_charge=mean(row['terminal_screen_charge'] for row in summaries))
                for stage in TERMINAL_STAGES[:-1]:
                    result[f'{stage}_draws'] = sum(row[stage] > 0 for row in summaries)
                return result

            def verdict(cells):
                result = base_verdict(cells)
                primary = [row for row in cells if row['arm'] == ARMS[-1] and design.FAMILIES[row['family']].qualified]
                ordinary = [row for row in primary if row['law'] in REGIMES]
                result['gates']['live_operational_harm'] = all(row['live_unconditional_upper'] <= .05 and
                    (row['live_conditional_upper'] is None or row['live_conditional_upper'] <= .05) for row in primary)
                result['gates']['ordinary_live_evidence'] = all(row['live_conditional_upper'] is not None for row in ordinary)
                result['passed'] = all(result['gates'].values())
                return result

            with patch.multiple(harness, cell=cell, verdict=verdict):
                yield


if __name__ == '__main__':
    with patch.multiple(cli, registration=registration, matrix=matrix):
        cli.main()
