"""Add a fixed pre-edit policy comparison to the sealed recurrent screening assessment."""

from itertools import product
from statistics import mean

from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.recurrent_screen_evaluation import ARMS, Evaluation as Screening, verdict as screening_verdict
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.triggered_audit_transfer import PHASES


NOMINATED_LAWS = 'dynamics', 'objective', 'actions'
ADAPTATION_GAIN = .04
INCUMBENT_AVAILABILITY = .80


class Evaluation(Screening):
    def __init__(self, *args, nominations):
        super().__init__(*args)
        self.nominations = nominations

    def case(self, family, law, draw):
        row = super().case(family, law, draw)
        if self.nominations.get(family) != law:
            return row
        seed = f'{self.namespace}:{family}:{draw}'
        arms = row['arms']
        values = {None: row['baseline']['value']}
        for ledger in arms.values():
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                ticket = live_at(ledger['timeline'], clock)
                values[ticket] = ledger['scores'][phase]['guarded']['value']
        for ledger in arms.values():
            before = row['switch']-1
            incumbent = live_at(ledger['timeline'], before)
            share = live_at(ledger['receipt']['release_probability'], before)
            if incumbent not in values:
                values[incumbent] = self.assess_ticket(family, law, seed, incumbent)['value']
            candidate = dict(available=incumbent is not None, operation=share, value=values[incumbent])
            for phase, clock in zip(PHASES, row['clocks'], strict=True):
                ticket = live_at(ledger['timeline'], clock)
                ledger['scores'][phase]['incumbent'] = dict(candidate, replaced=incumbent is not None and ticket is not None
                                                            and ticket != incumbent)
        check_incumbent(row)
        return row

    def aggregate(self, family, law, rows):
        cells = super().aggregate(family, law, rows)
        if self.nominations.get(family) != law:
            return cells
        tail = .005/(len(ARMS)*len(PHASES)*len(NOMINATED_LAWS))
        for cell in cells:
            clock = cell['phase']
            endpoints = [row['arms'][cell['arm']]['scores'][clock] for row in rows]
            incumbents = [score['incumbent'] for score in endpoints]
            baseline = [row['baseline']['value'] for row in rows]
            old_gains = [previous['operation']*(previous['value']-reference)
                         for previous, reference in zip(incumbents, baseline, strict=True)]
            contrasts = [score['guarded']['value']-before['value'] if before['available'] else 0.
                         for score, before in zip(endpoints, incumbents, strict=True)]
            cell.update(nominated=True, incumbent_available=sum(previous['available'] for previous in incumbents),
                        incumbent_replaced=sum(previous['replaced'] for previous in incumbents),
                        incumbent_offered_gain=mean(old_gains), adaptation_gain=mean(contrasts),
                        adaptation_lower=paired_lower(contrasts, tail))
        return cells


def check_incumbent(row):
    for ledger in row['arms'].values():
        time = row['switch']-1
        active = live_at(ledger['timeline'], time)
        share = live_at(ledger['receipt']['release_probability'], time)
        sampled, final = (ledger['scores'][clock]['incumbent'] for clock in PHASES)
        if (dict(sampled, replaced=False) != dict(final, replaced=False) or sampled['available'] != (active is not None)
                or sampled['operation'] != share or not 0. <= sampled['value'] <= row['ceiling']
                or active is None and sampled['value'] != row['baseline']['value']):
            raise ValueError('the counterfactual must assess the last available pre-edit ticket in the current law')
        for phase, clock in zip(PHASES, row['clocks'], strict=True):
            current = live_at(ledger['timeline'], clock)
            replaced = active is not None and current is not None and active != current
            if replaced != ledger['scores'][phase]['incumbent']['replaced']:
                raise ValueError('a learned replacement must change the effective controller')


def verdict(cells):
    inherited = screening_verdict(cells)
    qualified = [cell for cell in cells if cell['qualified'] and cell.get('nominated') and cell['arm'] == ARMS[-1]]
    nominated = {(cell['family'], cell['regime']) for cell in qualified}
    index = {(cell['family'], cell['regime'], cell['phase']): cell for cell in qualified}
    if len(qualified) != 6 or len(nominated) != 3 or {law for _, law in nominated} != set(NOMINATED_LAWS):
        raise ValueError('the replication requires three distinct registered adaptation nominations at both clocks')
    adaptability = []
    for family, law in sorted(nominated):
        records = [index[family, law, clock] for clock in PHASES]
        if all(cell['incumbent_available']/cell['draws'] >= INCUMBENT_AVAILABILITY
               and cell['adaptation_lower'] >= ADAPTATION_GAIN and cell['risk_pass'] for cell in records):
            adaptability.append((family, law))
    absolute = (inherited['joint_80'] == 15 and inherited['final_ordinary_safety'] == 15
                and inherited['adverse_safety_pass'] == 6 and inherited['stationary_pass'] == 3 and inherited['control_pass'] == 2)
    return dict(inherited, absolute_replication=absolute, paired_adaptation_passes=adaptability,
                replication_with_adaptation=absolute and len(adaptability) >= 2)
