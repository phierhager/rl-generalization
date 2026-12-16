"""Evaluate the frozen recurrent-readout treatments on later selected families."""

from unittest.mock import patch

from wide_transfer import combined_external_evaluation as common
from wide_transfer import repeated_readout_study as development
from wide_transfer.panel import REGIMES


ARMS, PHASES, LATE, EARLY = development.ARMS, development.PHASES, development.LATE, development.EARLY
TAIL = .005/(4*3*len(REGIMES)*len(LATE))


class Evaluation(development.Evaluation):
    def aggregate(self, family, law, rows):
        with patch.object(development, 'TAIL', TAIL):
            return super().aggregate(family, law, rows)


def validate(panel, row, identity):
    with patch.multiple(development, PANEL=panel, FAMILIES=panel.families):
        development.validate(row, identity)


def verdict(cells, memory_family):
    with patch.object(common, 'ARMS', ARMS):
        inherited = common.verdict(cells, memory_family)
    primary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
               if cell['qualified'] and cell['arm'] == ARMS[-1]}
    latest = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
              if cell['qualified'] and cell['arm'] == ARMS[1]}
    nominations = sorted({(family, law) for (family, law, _), cell in primary.items() if cell.get('nominated')})
    if len(nominations) != 3:
        raise ValueError('this panel requires three preregistered adaptation conditions')
    discovered, integrated, recertified = [], [], []
    for family, law in nominations:
        results = [primary[family, law, phase] for phase in LATE]
        if all(latest[family, law, phase]['incremental_gain_lower'] >= .08
               and latest[family, law, phase]['risk_pass'] for phase in LATE):
            discovered.append((family, law))
        if all(cell['incremental_gain_lower'] >= .06 and cell['initial_repeated_fit_lower'] >= .75
               and cell['risk_pass'] for cell in results):
            integrated.append((family, law))
        if all(cell['fresh_accumulated_lower'] >= .50 and cell['risk_pass'] for cell in results):
            recertified.append((family, law))
    gates = dict(absolute_replication=inherited['passed'], recurring_cue_transfer=bool(discovered),
                 accumulation_transfer=len(integrated) >= 2, accumulation_repair=len(recertified) >= 2,
                 early_unconditional_safety=all(primary[family, law, EARLY]['unconditional_pass']
                                                  for family, law in nominations))
    return dict(inherited, gates=gates, cue_transfer_nominations=discovered,
                accumulation_transfer_nominations=integrated, accumulated_repair_nominations=recertified,
                qualified_repeated_readouts=all(gates.values()))
