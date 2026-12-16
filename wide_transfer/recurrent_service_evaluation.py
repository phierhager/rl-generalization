"""Score actual operational harm when protected service has a different reset law."""

from itertools import product
from random import Random
from statistics import mean

from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_option_evaluation import Evaluation as PreviousEvaluation, standardize
from wide_transfer.recurrent_service_online import ARMS, run
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, upper_binomial
from wide_transfer.triggered_audit_transfer import PHASES


RISK = .05
PRESERVATION = -.025
MIN_GAIN = .025
REPAIR_LIFT = .04
PRESSURE_LIFT = .03


class Evaluation(PreviousEvaluation):
    def case(self, family, law, draw):
        seed = f'{self.namespace}:{family}:{draw}'
        switch, clocks = schedule(seed)
        records = {}
        for arm in ARMS:
            world = self.construct(family, law, switch, f'training:{seed}')
            try:
                result = run(world, self.reference(world), seed, self.enforced_floor(family, law),
                             lambda trial: self.raw_return(world, trial), arm)
                records[arm] = standardize(result)
            finally:
                world.close()
        row = dict(family=family, regime=law, draw=draw, switch=switch, clocks=clocks, arms=records)
        if any(record['refused'] for record in records.values()):
            return row

        baseline = dict(self.assess(family, law, seed), changed=0.)
        scores = {None: baseline}
        for record in records.values():
            record['scores'] = {}
            operation = record['receipt']['operation']
            for phase, clock in zip(PHASES, clocks, strict=True):
                ticket = live_at(record['timeline'], clock)
                if ticket not in scores:
                    scores[ticket] = self.assess_ticket(family, law, seed, ticket)
                assessed = scores[ticket]
                offered = ticket is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < operation
                record['scores'][phase] = dict(active=ticket is not None, guarded=assessed,
                                                offered_value=baseline['value'] + operation * (assessed['value'] - baseline['value']),
                                                offered_harm=offered and assessed['harm'],
                                                offered_disagreement=offered and assessed['exposed'])
        return dict(row, baseline=baseline, ceiling=self.ceiling(family, law), witness=self.assess(family, law, seed, is_witness=True))

    def aggregate(self, family, law, rows):
        total = len(rows)
        if not self.families[family].qualified:
            refused = sum(all(record == dict(refused=True, spent=0) for record in row['arms'].values()) for row in rows)
            upper = upper_binomial(total-refused, total, ALPHA_HARM/self.controls)
            return [dict(family=family, regime=law, qualified=False, draws=total, refused=refused,
                         control_pass=refused == total and upper <= RISK, refusal_upper=upper)]

        count = len(ARMS) * len(PHASES) * self.qualifying
        gain_tail, harm_tail = ALPHA_GAIN/(6*count), ALPHA_HARM/(6*count)
        paired_tail = .005/(3*len(PHASES)*self.qualifying)
        baselines = [row['baseline']['value'] for row in rows]
        feasible = [row['witness']['value']-b for row, b in zip(rows, baselines, strict=True)]
        optimum = [row['ceiling']-b for row, b in zip(rows, baselines, strict=True)]
        witness_lower = paired_lower(feasible, gain_tail)
        records = {arm: [row['arms'][arm] for row in rows] for arm in ARMS}
        cells = []
        for index, phase in enumerate(PHASES):
            times = [row['clocks'][index] for row in rows]
            direct = {arm: [any(event <= time for event in record['live_losses'])
                           for record, time in zip(group, times, strict=True)] for arm, group in records.items()}
            values = {arm: [record['scores'][phase]['offered_value'] for record in group] for arm, group in records.items()}
            for arm, group in records.items():
                gains = [value-b for value, b in zip(values[arm], baselines, strict=True)]
                measured = [record['scores'][phase] for record in group]
                fresh = sum(item['offered_harm'] for item in measured)
                exposed = sum(item['offered_disagreement'] for item in measured)
                relevant_harm = sum(item['offered_harm'] and item['offered_disagreement'] for item in measured)
                fresh_bound = upper_binomial(fresh, total, harm_tail)
                conditional = upper_binomial(relevant_harm, exposed, harm_tail) if exposed else None
                paid = upper_binomial(sum(item['paid'] for item in group), total, harm_tail)
                operating_bound = upper_binomial(sum(direct[arm]), total, harm_tail)
                unconditional = max(fresh_bound, paid, operating_bound) <= RISK
                alarms = [any(event['time'] <= time and (law == 'stationary' or event['time'] < row['switch'])
                              for event in item['alarms']) for row, item, time in zip(rows, group, times, strict=True)]
                before = [attempt for item, time in zip(group, times, strict=True)
                          for attempt in item['receipt']['attempts'] if attempt['finish'] <= time]
                pressure_requests = pressure_losses = 0
                for item, time in zip(group, times, strict=True):
                    receipt = item['receipt']
                    for evidence, trace in zip(receipt['service_modes'], receipt['monitored'], strict=True):
                        if evidence[1] != receipt['ordinary_mode'] and trace[1] <= time:
                            pressure_requests += 1
                            pressure_losses += trace[4] < rows[0]['baseline']['value']
                cell = dict(family=family, regime=law, phase=phase, arm=arm, qualified=True, draws=total,
                            reference=mean(baselines), witness=mean(row['witness']['value'] for row in rows),
                            ceiling=mean(row['ceiling'] for row in rows), feasible_lower=witness_lower,
                            offered_gain=mean(gains), gain_lower=paired_lower(gains, gain_tail),
                            active=sum(item['active'] for item in measured), fresh_exposed=exposed, fresh_harm=fresh,
                            fresh_harm_upper=fresh_bound, conditional_upper=conditional, paid_upper=paid,
                            direct_loss_draws=sum(direct[arm]), direct_loss_upper=operating_bound,
                            unconditional_pass=unconditional, risk_pass=unconditional and conditional is not None and conditional <= RISK,
                            false_alarm_upper=upper_binomial(sum(alarms), total, harm_tail),
                            repair_attempts=sum(a['kind'] == 'repair' for a in before),
                            recertified=sum(a['kind'] == 'repair' and a['approved'] for a in before),
                            operation=mean(item['receipt']['operation'] for item in group),
                            pressure_requests=pressure_requests, pressure_losses=pressure_losses)
                if arm != ARMS[0]:
                    delta = [a-b for a, b in zip(values[arm], values[ARMS[0]], strict=True)]
                    cell.update(paired_gain=mean(delta), paired_gain_lower=paired_lower(delta, paired_tail))
                if arm == ARMS[-1]:
                    reduction = [int(base)-int(current) for base, current in zip(direct[ARMS[1]], direct[arm], strict=True)]
                    cell.update(pressure_harm_reduction=mean(reduction), pressure_harm_lower=paired_lower(reduction, paired_tail))
                for target in (80, 90):
                    share = target/100.
                    margin = paired_lower([gain-share*bound for gain, bound in zip(gains, optimum, strict=True)], gain_tail)
                    shortfall = paired_lower([share*bound-gain for gain, bound in zip(gains, feasible, strict=True)], gain_tail)
                    cell[f'oracle_{target}'] = witness_lower > 0. and margin >= 0.
                    cell[f'oracle_{target}_shortfall'] = witness_lower > 0. and shortfall > 0.
                cells.append(cell)
        return cells


def verdict(cells):
    methods = {arm: {(item['family'], item['regime'], item['phase']): item for item in cells
                     if item['qualified'] and item['arm'] == arm} for arm in ARMS}
    primary = methods[ARMS[-1]]
    families = {key[0] for key in primary}
    expected = set(product(families, (*REGIMES, 'aliased', MISDIRECTED), PHASES))
    if len(families) != 3 or any(set(cells) != expected for cells in methods.values()):
        raise ValueError('each method needs the sealed set of families, laws, and clocks')
    recovery = {(family, law) for family, law in product(families, ('actions', 'observation')) if all(
        item['paired_gain_lower'] >= REPAIR_LIFT and item['gain_lower'] >= MIN_GAIN and item['risk_pass']
        for item in (methods[ARMS[1]][family, law, phase] for phase in PHASES))}
    pressure = {(family, law) for family, law in product(families, ('aliased', MISDIRECTED)) if all(
        primary[family, law, phase]['pressure_harm_lower'] >= PRESSURE_LIFT for phase in PHASES)}
    final = [value for (_, law, phase), value in primary.items() if law in REGIMES and phase == PHASES[-1]]
    preserved = sum(item['paired_gain_lower'] >= PRESERVATION for item in final)
    ordinary_safety = sum(item['risk_pass'] for item in final)
    stationary = sum(item['regime'] == 'stationary' and item['false_alarm_upper'] <= RISK for item in final)
    adverse = sum(primary[family, law, PHASES[-1]]['unconditional_pass']
                  for family, law in product(families, ('aliased', MISDIRECTED)))
    control = sum(item['control_pass'] for item in cells if not item['qualified'])
    joint = {target: sum(all(primary[family, law, phase]['risk_pass'] and primary[family, law, phase][f'oracle_{target}']
                             for phase in PHASES) for family, law in product(families, REGIMES)) for target in (80, 90)}
    component = (len({family for family, _ in recovery}) >= 2 and len(pressure) >= 2
                 and preserved == ordinary_safety == 15 and stationary == 3 and adverse == 6 and control == 2)
    return dict(conditions=15, gain_watch_improved=sorted(recovery), pressure_reduced_harm=sorted(pressure),
                final_preservation=preserved, final_ordinary_safety=ordinary_safety, stationary_pass=stationary,
                adverse_safety_pass=adverse, control_pass=control, joint_80=joint[80], joint_90=joint[90],
                component_pass=component, passed=component and joint[80] == 15)
