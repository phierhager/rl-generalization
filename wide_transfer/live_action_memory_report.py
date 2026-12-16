"""Score matched live repair with and without a certified frame-policy prior."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import live_action_memory_development as study
from wide_transfer import protected_action_memory_report as preceding
from wide_transfer.live_frame_memory_external_tasks import DISPATCH, SYNDROME
from wide_transfer.local_effect_composition_study import bounded_lower
from wide_transfer.panel import REGIMES
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


BASE = 'live-action-memory-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.csv'
PRIOR = ROOT / 'wide_transfer/action-memory-development-verification.json'
SOURCES = ('WIDE_TRANSFER_LIVE_ACTION_MEMORY_DEVELOPMENT.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/frame_policy_transport.py', 'wide_transfer/live_action_memory_development.py',
           'wide_transfer/live_action_memory_report.py', 'wide_transfer/verify_live_action_memory_report.py',
           'wide_transfer/live_frame_memory_development.py', FIXTURE.relative_to(ROOT).as_posix(),
           PRIOR.relative_to(ROOT).as_posix())
TARGETS = {(family, study.fixed.disclosed.NOMINATIONS[family]) for family in (DISPATCH, SYNDROME)}
PHASES = 'early', 'sampled', 'final', 'cumulative'
FLAGS = ('initial_approval', 'prior_approval', 'prior_approval_checked', 'guided_approval', 'fresh_approval', 'checked', 'active', 'exposed',
         'operating_raw', 'assessment_raw', 'paid', 'scope')


def manifest():
    prior = read_json(PRIOR)
    if prior['registration'] != preceding.lock() or prior['exact_replays'] != len(preceding.study.DRAWS)+1:
        raise ValueError('require the independently verified fixed-law action-memory comparison')
    return dict(namespace=study.NAMESPACE, preceding_study=prior['registration'], engineering=study.ENGINEERING,
                draws=list(study.DRAWS), sources={path: file_hash(ROOT/path) for path in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered live repair comparison changed')
    return file_hash(LOCK)


def read_draw(path, draw):
    expected = {(family, law): study.fixed.panel(family).FAMILIES[family].qualified
                for _, (family, law, _) in study.roster(draw)}
    records = defaultdict(dict)
    for row in read_csv(path):
        key, arm = (row['family'], row['law']), row['arm']
        if key not in expected or int(row['draw']) != draw or arm not in study.ARMS or arm in records[key]:
            raise ValueError('require unique matched results for every registered condition and arm')
        records[key][arm] = row
    for key, qualified in expected.items():
        group = records[key]
        if set(group) != set(study.ARMS) or any(row['refused'] != str(not qualified) for row in group.values()):
            raise ValueError('all treatments must preserve interface qualification')
        preceding_approval = {group[arm]['initial_approval'] for arm in (study.FRESH, study.WARM)}
        if qualified and len(preceding_approval) != 1:
            raise ValueError('treatments must match first approval before possible transport')
        for arm, row in group.items():
            if len(bytes.fromhex(row['trace_sha256'])) != 32:
                raise ValueError('every comparison requires the complete trace identity')
            if not qualified:
                if int(row['spent']) or any(row[phase] for phase in PHASES):
                    raise ValueError('refused controls must spend zero and receive no assessment')
                continue
            fits, queries = int(row['prior_fits']), int(row['prior_queries'])
            if (int(row['spent']) <= 0 or any(row[name] not in ('True', 'False') for name in FLAGS)
                    or not all(isfinite(float(row[phase])) and -1. <= float(row[phase]) <= 1.+1e-12 for phase in PHASES)
                    or not 0 <= fits <= int(row['edited_fits']) or not fits <= queries <= 8*fits
                    or arm != study.WARM and queries > 0
                    or row['prior_approval']=='True' and (not fits or row['fresh_approval']!='True')
                    or row['prior_approval']!='True' and any(row[k]=='True' for k in ('prior_approval_checked','guided_approval'))
                    or bool(row['first_fresh']) != (row['fresh_approval']=='True')):
                raise ValueError('require valid gain, protected query counts and synchronized release measurements')
        yield key, group


def cells_for(key, groups, tail):
    warm = [group[study.WARM] for group in groups]
    for arm in study.ARMS:
        rows = [group[arm] for group in groups]
        active = sum(row['active']=='True' for row in rows)
        exposed = [row for row in rows if row['exposed']=='True']
        def harmful(row):
            return row['operating_raw']=='True' or row['assessment_raw']=='True'

        harms = sum(map(harmful, rows))
        exposed_harms = sum(map(harmful, exposed))
        delays = [int(row['first_fresh']) for row in rows if row['first_fresh']]
        flags = {name: sum(row[name]=='True' for row in rows) for name in FLAGS}
        yield dict(family=key[0], law=key[1], arm=arm, draws=len(rows), **flags, harms=harms,
                   conditional_upper=upper_binomial(exposed_harms, len(exposed), tail) if exposed else None,
                   unconditional_upper=upper_binomial(harms, len(rows), tail),
                   active_upper=upper_binomial(active, len(rows), tail),
                   prior_fits=sum(int(row['prior_fits']) for row in rows),
                   prior_queries=sum(int(row['prior_queries']) for row in rows),
                   mean_fresh_delay=mean(delays) if delays else None,
                   **{phase: mean(float(row[phase]) for row in rows) for phase in PHASES},
                   **{f'{phase}_lift_lower': bounded_lower([float(a[phase])-float(b[phase]) for a,b in zip(warm, rows, strict=True)])
                      for phase in PHASES})


def assemble(source, output):
    registration = lock()
    draws = (study.ENGINEERING, *study.DRAWS)
    paths = sorted(source.rglob('draw-*.csv'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files) or files.keys() != {f'draw-{draw}.csv' for draw in draws}:
        raise ValueError('require every registered source archive and the engineering fixture')
    if file_hash(files[f'draw-{study.ENGINEERING}.csv']) != file_hash(FIXTURE):
        raise ValueError('require the exact engineering fixture')
    cohorts = defaultdict(list)
    for draw in draws:
        for key, group in read_draw(files[f'draw-{draw}.csv'], draw):
            if draw != study.ENGINEERING:
                cohorts[key].append(group)
    if any(len(groups) != len(study.DRAWS) for groups in cohorts.values()):
        raise ValueError('require every matched draw per condition')
    qualifying = {key: groups for key, groups in cohorts.items() if groups[0][study.CONTROL]['refused']=='False'}
    tail = .05 / (3 * len(qualifying) * len(study.ARMS))
    cells = [row for key, groups in sorted(qualifying.items()) for row in cells_for(key, groups, tail)]
    index = {(row['family'], row['law'], row['arm']): row for row in cells}
    targets = {key: index[*key, study.WARM] for key in TARGETS}
    lifts = {key: row['final']-index[*key, study.FRESH]['final'] for key,row in targets.items()}
    ordinary = [row for row in cells if row['arm']==study.WARM and row['law'] in REGIMES]
    controls = [row for row in ordinary if (row['family'], row['law']) not in TARGETS]
    adverse = [row for row in cells if row['arm']==study.WARM and row['law'] not in REGIMES]
    gates = dict(transport=all(lift >= .10 for lift in lifts.values()),
                 early_frontier=all(row['early'] >= .80 for row in targets.values()),
                 late_frontier=all(min(row['sampled'],row['final']) >= .80 for row in targets.values()),
                 checked_repairs=all(row['prior_approval_checked'] >= .75*row['draws'] for row in targets.values()),
                 preservation=all(row['final'] >= index[row['family'], row['law'], study.FRESH]['final']-.05
                                  for row in controls),
                 ordinary_raw=all(row['operating_raw']==row['assessment_raw']==0 for row in ordinary),
                 adverse_withdrawal=all(row['active'] <= .05*row['draws']
                                        and row['active'] <= index[row['family'],row['law'],study.FRESH]['active']
                                        for row in adverse),
                 scope=all(row['paid']==row['scope']==0 for row in cells),
                 refusal=len(cohorts)-len(qualifying)==2)
    records = [row for draw in study.DRAWS for row in read_csv(files[f'draw-{draw}.csv'])]
    verdict = dict(registration=registration, passed=all(gates.values()), gates=gates, tail=tail, records=len(records),
                   potential_joint_80=sum(row['final']>=.80 and row['conditional_upper'] is not None
                                          and row['conditional_upper']<=.05 for row in ordinary),
                   named_lifts={f'{family}:{law}': lift for (family, law), lift in sorted(lifts.items())},
                   sources={path.name: file_hash(path) for path in paths})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'arms.csv', records)
    write_csv(output/'cells.csv', cells)
    write_json(output/'verdict.json', verdict)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_mutually_exclusive_group()
    commands.add_argument('--check-lock', action='store_true')
    commands.add_argument('--seal', action='store_true')
    cli.add_argument('--source', type=Path)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
    elif args.check_lock:
        print(lock())
    elif args.source and args.output:
        assemble(args.source, args.output)
    else:
        cli.error('provide the archived sources and report destination')
