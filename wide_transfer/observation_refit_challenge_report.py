"""Score fresh-fit challenges on the frozen live-development draws."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from wide_transfer import observation_payoff_binding_live_report as core
from wide_transfer import observation_refit_challenge_development as study
from wide_transfer.panel import REGIMES


ENGINEERING, DRAWS = 2290899, tuple(range(2290900, 2290912))


def assemble(source, output, engineering):
    rows, shards = core.load_draws(source, engineering, engineering_draw=ENGINEERING, draws=DRAWS, arms=study.ARMS)
    cells, matched = core.aggregate(rows)
    ordinary = sorted({(family, law) for family, law, arm in cells if arm == study.FRESH and law in REGIMES})
    pure = tuple((family, 'observation') for family in study.live.disclosed.PURE_READOUT)
    fallback = [cell for cell in cells.values() if cell['family'] == study.live.disclosed.REFUSAL]
    outcomes = {}
    for arm in (study.PROFILE, study.PAYOFF):
        def delta(key, phase, baseline):
            return cells[(*key, arm)][phase]-cells[(*key, baseline)][phase]

        qualifying = [key for key in pure if min(delta(key, phase, study.FRESH) for phase in core.LATE) >= .05
                      and min(cells[(*key, arm)][phase] for phase in core.LATE) >= .80
                      and cells[(*key, arm)]['full_by_final'] >= 2]
        preserve = sorted((delta(key, phase, study.FRESH), key, phase) for key in ordinary if key not in pure for phase in core.LATE)
        worst, worst_key, worst_phase = preserve[0]
        extra = {loss: sum(group[arm][loss] == 'True' and group[study.FRESH][loss] != 'True' for group in matched.values()
                           if group[arm]['refused'] == 'False') for loss in core.LOSSES}
        safe = all(cell['paid_loss'] == cell['scope_failure'] == 0 for cell in cells.values() if cell['arm'] == arm)
        gates = dict(gain=len(qualifying)==len(pure), preservation=worst >= -.05,
                     retained_gain=min(delta(key, phase, study.PREVIOUS) for key in pure for phase in core.LATE) >= -.05,
                     safety=safe and not any(extra.values()),
                     refusal=all(cell['refused']==cell['draws'] and cell['spent']==0 for cell in fallback if cell['arm']==arm))
        outcomes[arm] = dict(gates=gates, passed=all(gates.values()), supported=qualifying, extra_losses=extra,
                             early_lift={f'{family}/{law}': delta((family,law),'early',study.FRESH) for family,law in pure},
                             worst_preservation=dict(family=worst_key[0],law=worst_key[1],phase=worst_phase,lift=worst))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'arms.csv', rows)
    write_csv(output/'cells.csv', list(cells.values()))
    write_json(output/'verdict.json', dict(draws=len(DRAWS), records=len(rows), treatments=outcomes,
        sources={name:file_hash(path) for name,path in sorted(shards.items())}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--engineering', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assemble(args.source, args.output, args.engineering)
