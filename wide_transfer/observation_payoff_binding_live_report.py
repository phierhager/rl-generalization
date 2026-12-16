"""Score the registered live comparison on authenticated matched draws."""

import argparse
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, write_csv, write_json
from wide_transfer import observation_payoff_binding_live_development as study
from wide_transfer.panel import REGIMES


ENGINEERING, DRAWS = 2290799, tuple(range(2290800, 2290808))
CLOCKS, LOSSES = ('early', 'sampled', 'final', 'cumulative'), ('operating_loss', 'paid_loss', 'scope_failure', 'assessment_loss')
LATE, LIFT = ('sampled', 'final'), .05


def stage_mean(rows, key):
    values = [int(row[key]) for row in rows if row[key]]
    return mean(values) if values else None


def load_draws(source, engineering, *, engineering_draw=ENGINEERING, draws=DRAWS, arms=study.ARMS):
    files = tuple(source.rglob('draw-*.csv'))
    shards = {path.stem: path for path in files}
    if len(files) != len(shards) or set(shards) != {f'draw-{draw}' for draw in (engineering_draw, *draws)}:
        raise ValueError('require every registered scientific and engineering draw')
    if shards[f'draw-{engineering_draw}'].read_bytes() != engineering.read_bytes():
        raise ValueError('engineering must reproduce the frozen service traces')
    rows = []
    for draw in draws:
        with shards[f'draw-{draw}'].open(newline='', encoding='utf-8') as stream:
            recorded = list(DictReader(stream))
        expected = [(str(family), str(law), str(draw), arm) for _, (family, law, _) in study.cases(draw, 1) for arm in arms]
        actual = [(row['family'], row['law'], row['draw'], row['arm']) for row in recorded]
        if actual != expected or any(len(row['trace_sha256']) != 64 for row in recorded):
            raise ValueError('require the exact matched roster with complete trace digests')
        rows.extend(recorded)
    return rows, shards


def aggregate(rows):
    buckets, matched = defaultdict(list), defaultdict(dict)
    for row in rows:
        buckets[row['family'], row['law'], row['arm']].append(row)
        matched[row['family'], row['law'], row['draw']][row['arm']] = row
    cells = {}
    risk = study.disclosed.study.metric.live.upper_binomial
    for (family, law, arm), bucket in sorted(buckets.items()):
        measured = [r for r in bucket if r['refused'] == 'False']
        count = len(bucket)
        exposed = sum(row['exposed'] == 'True' for row in measured)
        losses = {name: sum(row[name] == 'True' for row in measured) for name in LOSSES}
        loss_count = sum(any(row[name] == 'True' for name in LOSSES) for row in measured)
        exposed_losses = sum(row['exposed'] == 'True' and any(row[name] == 'True' for name in LOSSES) for row in measured)
        cells[family, law, arm] = dict(family=family, law=law, arm=arm, draws=count,
            refused=count-len(measured), spent=sum(int(row['spent']) for row in bucket), exposed=exposed, **losses,
            unconditional_upper=risk(loss_count, count, .05) if measured else None,
            conditional_upper=risk(exposed_losses, exposed, .05) if exposed else None,
            bank_histories=sum(int(row['current_banks']) > 0 for row in measured),
            partial_mapping_histories=sum(int(row['partial_matches']) > 0 for row in measured),
            binding_charge=mean(int(row['binding_charge']) for row in measured) if measured else None,
            mean_first_fit=stage_mean(measured, 'first_fit_charge'),
            mean_first_audit=stage_mean(measured, 'first_audit_charge'),
            mean_first_approval=stage_mean(measured, 'first_fresh_delay'),
            full_by_early=sum(int(row['full_by_early']) > 0 for row in measured),
            full_by_final=sum(int(row['full_by_final']) > 0 for row in measured),
            **{phase: mean(float(row[phase]) for row in measured) if measured else None for phase in CLOCKS})

    return cells, matched


def assemble(source, output, engineering):
    rows, shards = load_draws(source, engineering)
    cells, matched = aggregate(rows)
    ordinary = sorted({(family, law) for family, law, arm in cells if law in REGIMES and arm == study.FRESH})
    controls = study.FRESH, study.PARTIAL
    learned = study.PROFILE, study.PAYOFF
    nominated = {(family, 'observation') for family in study.disclosed.PURE_READOUT}
    outcomes = {}
    for arm in learned:
        lift = {(family, law): {phase: min(cells[family, law, arm][phase] - cells[family, law, base][phase]
                                          for base in controls) for phase in CLOCKS} for family, law in ordinary}
        supports = [key for key in ordinary if key in nominated and min(lift[key][phase] for phase in LATE) >= LIFT
                    and min(cells[(*key, arm)][phase] for phase in LATE) >= .80
                    and cells[(*key, arm)]['full_by_final'] >= 2]
        early = [key for key in ordinary if key in nominated and lift[key]['early'] >= LIFT]
        extra = {loss: sum(group[arm][loss] == 'True' and any(group[base][loss] != 'True' for base in controls)
                           for group in matched.values() if group[arm]['refused'] == 'False') for loss in LOSSES}
        all_safe = all(cell['paid_loss'] == cell['scope_failure'] == 0
                       for cell in cells.values() if cell['arm'] == arm)
        outcomes[arm] = dict(supported=supports, early_lift=early, extra_losses=extra, positive=bool(supports),
            preservation=all(lift[key][phase] >= -LIFT for key in ordinary if key not in supports for phase in LATE),
            safety=all_safe and not any(extra.values()), refusal=all(cell['refused'] == cell['draws'] and cell['spent'] == 0
                                                        for cell in cells.values() if cell['law'] not in REGIMES
                                                        and cell['family'] == study.disclosed.REFUSAL))
    rank = {f'{family}/{law}': min(cells[family, law, study.PAYOFF][phase] - cells[family, law, study.PROFILE][phase]
                                  for phase in LATE) for family, law in sorted(nominated)}
    gate = max(rank.values()) >= .03 and min(rank.values()) >= -LIFT
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'arms.csv', rows)
    write_csv(output/'cells.csv', list(cells.values()))
    write_json(output/'verdict.json', dict(draws=len(DRAWS), records=len(rows), payoff_ranking=gate, payoff_late_lifts=rank,
                  treatments=outcomes, sources={name:file_hash(path) for name,path in sorted(shards.items())}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--engineering', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assemble(args.source, args.output, args.engineering)
