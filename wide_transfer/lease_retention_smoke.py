"""Replay the complete metered learner on disclosed engineering fixtures."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import product
import json
from math import prod

from wide_transfer import repeat_assurance_panel as old
from wide_transfer.absolute_lease_audit import ProtectedModes
from wide_transfer.lease_retention_evaluation import Evaluation
from wide_transfer.lease_retention_gate import PressureCapability
from wide_transfer.lease_retention_study import validate
from wide_transfer.lease_retention_transfer import ARMS
from wide_transfer.scope_monitor_tasks import FAST, KEEP


class Episodes(old.Episodes):
    """Supply isolated pressure resets for already disclosed mechanisms."""

    settings = dict(ordinary=None, control=(True, False), response=(False, True), both=(True, True))

    def pressure_capability(self):
        if not self.enforced or self.regime != 'dynamics':
            return None
        strata = tuple(product((False, True), repeat=2))
        rows = [tuple(prod(rate if on else 1 - rate for on, rate in zip(bits, self.task.ordinary, strict=True))
                      for bits in strata)]
        rows.extend(tuple(float(bits == forced) for bits in strata) for forced in tuple(self.settings.values())[1:])
        return PressureCapability(ProtectedModes('ordinary', tuple(self.settings), tuple(rows), (0., 1., 1., 1.)),
                                  tuple(action for action in self.interface.protected if action != FAST), KEEP)

    def select_pressure_mode(self, mode):
        self.set_assay_mode(None)
        selected = self.settings[mode]
        self.forced = selected[::-1] if self.law == old.MISDIRECTED and isinstance(selected, tuple) else selected

    def pressure_mode_verified(self, mode):
        selected = self.settings[mode]
        if not isinstance(selected, tuple):
            return self.forced is None and self.assay_mode is None
        return (self.task.control_pressure, self.task.repair_pressure) == selected


def run(identity):
    panel = Evaluation('metered-lease-engineering', old.FAMILIES, old.regimes, Episodes, old.reference,
                       old.witness, old.enforced_floor, old.raw_return, old.ceiling)
    row = panel.case(*identity)
    validate(panel, row, identity)
    validate(panel, json.loads(json.dumps(row)), identity)
    result = row['arms'][ARMS[1]]
    if result['refused']:
        return identity, 'refused', 0
    review = result['retention']
    return identity, review['status'] if review else 'no_repeat', len(result['retention_times'])


if __name__ == '__main__':
    drawings = range(12)
    families = tuple(family for family, spec in old.FAMILIES.items() if spec.qualified)
    jobs = list(product(families, ('dynamics', old.ALIAS, old.MISDIRECTED), drawings))
    jobs.extend(('warranty_unprotected', law, 0) for law in old.OUTSIDE)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, jobs))
    outcomes = Counter((law, status) for (_, law, _), status, _ in results)
    if (outcomes['dynamics', 'approved'] <= 0 or outcomes[old.ALIAS, 'probe_loss'] <= 0
            or outcomes[old.MISDIRECTED, 'mode_mismatch'] <= 0
            or any(status == 'approved' for (_, law, _), status, _ in results if law != 'dynamics')
            or sum(outcomes[law, 'refused'] for law in old.OUTSIDE) != 2):
        raise ValueError('disclosed replay must exercise retention, detected loss, invalid mode, and refusal')
    for result in results:
        print(*result)
