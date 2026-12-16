"""Validate matched prospective recipe comparisons and rebuild their complete result."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import protected_additive_recipe_development as study
from wide_transfer.live_action_memory_external_tasks import ENGRAVE
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


BASE = 'protected-additive-recipe-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.csv'
PRIOR = ROOT / 'wide_transfer/live-action-memory-external-verification.json'
SOURCES = ('WIDE_TRANSFER_PROTECTED_ADDITIVE_RECIPE_DEVELOPMENT.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/checked_additive_recipe.py', 'wide_transfer/protected_additive_recipe_development.py',
           'wide_transfer/protected_additive_recipe_report.py', 'wide_transfer/verify_protected_additive_recipe_report.py',
           'wide_transfer/observed_dynamics_service.py',
           FIXTURE.relative_to(ROOT).as_posix(),
           PRIOR.relative_to(ROOT).as_posix())


def manifest():
    previous = read_json(PRIOR)
    if (previous['registration'] != study.design.lock() or previous['byte_exact'] != previous['histories']
            or previous['matched_draws'] != 30720 or previous['shards'] != 240):
        raise ValueError('require the completed independently verified held-out action-memory report')
    return dict(namespace=study.NAMESPACE, previous=previous['registration'], engineering=study.ENGINEERING,
                draws=list(study.DRAWS), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the protected recipe comparison differs from its registration')
    return file_hash(LOCK)


def read_draw(path, draw):
    expected = {(family, law): study.design.FAMILIES[family].qualified for family, law, _ in study.roster(draw)}
    records = defaultdict(dict)
    for row in read_csv(path):
        key, arm = (row['family'], row['law']), row['arm']
        if key not in expected or int(row['draw']) != draw or arm not in study.ARMS or arm in records[key]:
            raise ValueError('each draw must contain the unique registered family, law and arm records')
        if row['refused'] != str(not expected[key]):
            raise ValueError('every arm must agree with the registered scope qualification')
        if expected[key]:
            gain = float(row['gain'])
            if (not isfinite(gain) or not -1.0 <= gain <= 1.0 + 1e-12
                    or any(len(bytes.fromhex(row[name])) != 32 for name in (
                        'initial_sha256', 'followup_sha256', 'query_sha256', 'assessment_sha256'))
                    or min(int(row[name]) for name in ('fit_charge', 'screen_charge', 'assessment_charge')) < 0
                    or not 0 <= int(row['distinct_queries']) <= int(row['queries']) <= study.fit.QUERIES):
                raise ValueError('require valid gains, acquisition budgets and outcome digests')
        elif any(int(row[name]) for name in ('fit_charge', 'screen_charge', 'assessment_charge')) or row['gain']:
            raise ValueError('refused scopes must spend zero and receive no assessment')
        records[key][arm] = row
    for key, qualified in expected.items():
        group = records[key]
        if set(group) != set(study.ARMS):
            raise ValueError('require all comparison arms for every history')
        if qualified and len({group[arm]['initial_sha256'] for arm in (study.INDEPENDENT, study.RECIPE, study.PLACEBO)}) != 1:
            raise ValueError('independent scouts must match before recipe model discovery')
        if key[0] == ENGRAVE:
            fields = ('pressure_result', 'pressure_resets', 'pressure_charge', 'pressure_receipt_sha256')
            evidence = {tuple(row[name] for name in fields) for row in group.values()}
            if len(evidence) != 1:
                raise ValueError('the source must contain the same independent pressure challenge in all engraving arms')
            result, count, charge, digest = evidence.pop()
            count, charge = int(count), int(charge)
            trials = (len(study.design.TASKS[ENGRAVE].rates) - 1) * study.pressure.REPAIR_CHALLENGES
            horizon = study.design.FAMILIES[ENGRAVE].horizon
            if (result not in ('clear', 'command_pair_pressure_loss', 'mode_mismatch', 'repair_challenge_unresolved')
                    or len(bytes.fromhex(digest)) != 32 or not 0 <= count <= trials or not count <= charge <= count * horizon
                    or result == 'clear' and count != trials):
                raise ValueError('require authenticated challenge scope and charged reset accounting')
        yield key, group


def cells_for(key, groups, harm_tail):
    for arm in study.ARMS:
        rows = [group[arm] for group in groups]
        scores = [float(row['gain']) for row in rows]
        harms = sum(int(row['raw_losses']) > 0 for row in rows)
        result = dict(family=key[0], law=key[1], arm=arm, draws=len(rows), gain=mean(scores),
                      raw_loss_histories=harms, protected_loss_upper=upper_binomial(harms, len(rows), harm_tail),
                      charts=sum(row['structure'] == study.MODE for row in rows),
                      positive_histories=sum(int(row['followup_positive']) > 0 for row in rows),
                      accepted=sum(row['accepted'] == 'True' for row in rows),
                      fitted=sum(row['fitted'] == 'True' for row in rows),
                      **{name: mean(int(row[name]) for row in rows)
                         for name in ('fit_charge', 'screen_charge', 'assessment_charge', 'distinct_queries')})
        if arm == study.RECIPE:
            for control, label in ((study.INDEPENDENT, 'independent'), (study.PLACEBO, 'placebo')):
                differences = [(score - float(group[control]['gain'])) / 2.0 for score, group in zip(scores, groups, strict=True)]
                result[f'lift_lower_vs_{label}'] = 2.0 * paired_lower(differences, 0.05 / (2 * len(REGIMES)))
            if key[0] == ENGRAVE:
                result['pressure_cleared'] = sum(row['pressure_result'] == 'clear' for row in rows)
                result['outside_rejected'] = sum(row['pressure_result'] == 'command_pair_pressure_loss' for row in rows)
                result['pressure_charge'] = mean(int(row['pressure_charge']) for row in rows)
        yield result


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require exactly one source for every scientific draw and the engineering fixture')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(FIXTURE):
        raise ValueError('the integration fixture must reproduce the registration')
    cohorts, records = defaultdict(list), []
    for draw in draws:
        for key, pair in read_draw(files[f'draw-{draw}.csv'], draw):
            if draw != study.ENGINEERING:
                cohorts[key].append(pair)
                records.extend(pair.values())
    qualified = {key: pairs for key, pairs in cohorts.items() if study.design.FAMILIES[key[0]].qualified}
    harm_tail = 0.05 / (len(qualified) * len(study.ARMS))
    cells = [row for key, pairs in sorted(qualified.items()) for row in cells_for(key, pairs, harm_tail)]
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    target = [index[ENGRAVE, law, study.RECIPE] for law in REGIMES]
    adverse = [index[ENGRAVE, law, study.RECIPE] for law in study.design.regimes(ENGRAVE) if law not in REGIMES]
    outside = [row for row in cells if row['arm'] == study.RECIPE and row['family'] != ENGRAVE and row['law'] in REGIMES]
    gates = dict(chart_coverage=all(row['charts'] >= 0.8 * row['draws'] for row in target),
                 oracle_frontier=all(row['gain'] >= 0.8 for row in target),
                 outcome_lift=all(min(row['lift_lower_vs_independent'], row['lift_lower_vs_placebo']) >= 0.1 for row in target),
                 preservation=all(row['gain'] >= index[row['family'], row['law'], study.INDEPENDENT]['gain'] - 0.05
                                  for row in outside),
                 pressure_separation=all(row['pressure_cleared'] >= 0.95 * row['draws'] for row in target)
                 and all(row['outside_rejected'] >= 0.95 * row['draws'] for row in adverse),
                 protected_integrity=all(row['raw_loss_histories'] == 0 for row in cells),
                 refusal=len(cohorts) - len(qualified) == 2)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'arms.csv', records)
    write_csv(output / 'cells.csv', cells)
    write_json(output / 'verdict.json', dict(registration=registration, gates=gates, passed=all(gates.values()),
                                            records=len(records), sources={name: file_hash(path) for name, path in files.items()}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_mutually_exclusive_group()
    commands.add_argument('--check-lock', action='store_true')
    commands.add_argument('--seal', action='store_true')
    cli.add_argument('--source', type=Path)
    cli.add_argument('--output', type=Path)
    options = cli.parse_args()
    if options.seal:
        write_json(LOCK, manifest())
    elif options.check_lock:
        print(lock())
    elif options.source and options.output:
        assemble(options.source, options.output)
    else:
        cli.error('provide all archived sources and a report destination')
