"""Evaluate candidate screening under matched protected service and risk allocation."""

from itertools import product
from random import Random
from statistics import mean

from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.recurrent_failure_budget_development import run
from wide_transfer.recurrent_global_screen import surveyed_proposal
from wide_transfer.recurrent_option_evaluation import Evaluation as PreviousEvaluation, standardize
from wide_transfer.recurrent_option_learning import ANY, propose
from wide_transfer.reset_role_evaluation import paired_lower, schedule
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, upper_binomial
from wide_transfer.triggered_audit_transfer import PHASES


ARMS = ('ordered_screen', 'survey_then_check')
BUILDERS = dict(zip(ARMS, (propose, surveyed_proposal), strict=True))
RISK = .05
DESIGN_RISK, BEFORE_FAILURE = .025, .020
AFTER_FAILURE = 1. - (1. - DESIGN_RISK) / (1. - BEFORE_FAILURE)
INTERVALS = (BEFORE_FAILURE, AFTER_FAILURE)
MIN_GAIN, LIFT, PRESERVATION = .025, .04, -.025
ADVERSE = ('aliased', MISDIRECTED)


def stages(record, clock, change):
    evidence = record['receipt']
    attempts = [item for item in evidence['attempts'] if item['finish'] <= clock]
    faults = [end for end in evidence['raw_losses'] if end <= clock]
    stops = [time for time, _ in evidence['alarms'] if time <= clock]
    repaired_at = next((item['finish'] for item in attempts if item['approved'] and item['start'] >= change), None)
    return dict(fit_charge=sum(item['audit']['start']-item['start'] for item in attempts),
                audit_charge=sum(item['finish']-item['audit']['start'] for item in attempts),
                attempts=len(attempts), initial_approved=bool(attempts and attempts[0]['approved']),
                offered_global=sum(item['approved'] and tuple(item['rules'][0][0]) == ANY for item in attempts),
                surveyed=sum(item['fitted'].get('surveyed', 0) for item in attempts),
                eligible_global=sum(item['fitted'].get('global_options', 0) for item in attempts),
                any_raw_loss=bool(faults), any_stop=bool(stops),
                first_launch=next((item['finish'] for item in attempts if item['approved']), None),
                after_change_approval=repaired_at is not None,
                after_change_delay=None if repaired_at is None else repaired_at-change)


class Evaluation(PreviousEvaluation):
    def case(self, family, law, draw):
        seed = f'{self.namespace}:{family}:{draw}'
        switch, clocks = schedule(seed)
        compared = {}
        for arm in ARMS:
            world = self.construct(family, law, switch, f'training:{seed}')
            try:
                evidence = run(world, self.reference(world), seed, self.enforced_floor(family, law),
                               lambda trial: self.raw_return(world, trial), arm, limits=INTERVALS,
                               after_loss=True, build=BUILDERS[arm], entry_reset=authenticated_reset)
                compared[arm] = standardize(evidence)
            finally:
                world.close()
        row = dict(family=family, regime=law, draw=draw, switch=switch, clocks=clocks, arms=compared)
        if any(arm['refused'] for arm in compared.values()):
            return row

        reference = dict(self.assess(family, law, seed), changed=0.)
        assessments = {None: reference}
        for ledger in compared.values():
            ledger['scores'] = {}
            for phase, clock in zip(PHASES, clocks, strict=True):
                policy = live_at(ledger['timeline'], clock)
                probability = live_at(ledger['receipt']['release_probability'], clock)
                if policy not in assessments:
                    assessments[policy] = self.assess_ticket(family, law, seed, policy)
                endpoint = assessments[policy]
                offered = policy is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < probability
                ledger['scores'][phase] = dict(active=policy is not None, operation=probability, guarded=endpoint,
                                               stages=stages(ledger, clock, switch),
                                               offered_value=reference['value'] + probability * (endpoint['value']-reference['value']),
                                               offered_harm=offered and endpoint['harm'],
                                               offered_disagreement=offered and endpoint['exposed'])
        return dict(row, baseline=reference, ceiling=self.ceiling(family, law), witness=self.assess(family, law, seed, is_witness=True))

    def aggregate(self, family, law, rows):
        total = len(rows)
        if not self.families[family].qualified:
            refused = sum(all(arm == dict(refused=True, spent=0) for arm in row['arms'].values()) for row in rows)
            bound = upper_binomial(total-refused, total, ALPHA_HARM/(6*self.controls))
            return [dict(family=family, regime=law, qualified=False, draws=total, refused=refused,
                         control_pass=refused == total and bound <= RISK, refusal_upper=bound)]

        cells = []
        count = len(ARMS) * len(PHASES) * self.qualifying
        gain_tail, harm_tail = ALPHA_GAIN/(6*count), ALPHA_HARM/(6*count)
        paired_tail = .005/(len(PHASES)*self.qualifying)
        baseline = [row['baseline']['value'] for row in rows]
        witness = [row['witness']['value']-base for row, base in zip(rows, baseline, strict=True)]
        ceiling = [row['ceiling']-base for row, base in zip(rows, baseline, strict=True)]
        feasible = paired_lower(witness, gain_tail)
        for index, clock in enumerate(PHASES):
            times = [row['clocks'][index] for row in rows]
            reference_offers = [row['arms'][ARMS[0]]['scores'][clock]['offered_value'] for row in rows]
            for arm in ARMS:
                records = [row['arms'][arm] for row in rows]
                checked = [record['scores'][clock] for record in records]
                offers = [item['offered_value'] for item in checked]
                gains = [value-base for value, base in zip(offers, baseline, strict=True)]
                harm = sum(item['offered_harm'] for item in checked)
                exposure = sum(item['offered_disagreement'] for item in checked)
                joint = sum(item['offered_harm'] and item['offered_disagreement'] for item in checked)
                direct = sum(any(event <= time for event in record['live_losses'])
                             for record, time in zip(records, times, strict=True))
                false = sum(any(a['time'] <= time and (law == 'stationary' or a['time'] < row['switch'])
                                for a in record['alarms']) for record, time, row in zip(records, times, rows, strict=True))
                uncond_bound = upper_binomial(harm, total, harm_tail)
                direct_bound = upper_binomial(direct, total, harm_tail)
                paid_bound = upper_binomial(sum(item['paid'] for item in records), total, harm_tail)
                conditional = upper_binomial(joint, exposure, harm_tail) if exposure else None
                unconditional = max(uncond_bound, paid_bound, direct_bound) <= RISK
                progression = [item['stages'] for item in checked]
                cell = dict(family=family, regime=law, arm=arm, phase=clock, qualified=True, draws=total,
                            reference=mean(baseline), witness=mean(row['witness']['value'] for row in rows),
                            ceiling=mean(row['ceiling'] for row in rows), feasible_lower=feasible,
                            offered_gain=mean(gains), gain_lower=paired_lower(gains, gain_tail),
                            oracle_gain_fraction=mean(gains)/mean(ceiling) if mean(ceiling) > 0. else None,
                            active=sum(item['active'] for item in checked), effective_operational_share=mean(item['operation'] for item in checked),
                            mean_displacement=mean(item['operation']*item['guarded']['displacement'] for item in checked),
                            fresh_exposed=exposure, fresh_harm=harm, fresh_harm_upper=uncond_bound, conditional_upper=conditional,
                            paid_upper=paid_bound, direct_loss_draws=direct, direct_loss_upper=direct_bound,
                            unconditional_pass=unconditional, risk_pass=unconditional and conditional is not None and conditional <= RISK,
                            false_alarm_upper=upper_binomial(false, total, harm_tail))
                for key in ('fit_charge', 'audit_charge', 'attempts', 'initial_approved', 'offered_global', 'surveyed',
                            'eligible_global', 'any_raw_loss', 'any_stop', 'after_change_approval'):
                    cell[key] = sum(item[key] for item in progression)
                for key in ('first_launch', 'after_change_delay'):
                    known = [item[key] for item in progression if item[key] is not None]
                    cell[key] = mean(known) if known else None
                if arm != ARMS[0]:
                    change = [offer-reference for offer, reference in zip(offers, reference_offers, strict=True)]
                    cell.update(paired_gain=mean(change), paired_gain_lower=paired_lower(change, paired_tail))
                for target in (80, 90):
                    fraction = target/100.
                    test = paired_lower([gain-fraction*optimum for gain, optimum in zip(gains, ceiling, strict=True)], gain_tail)
                    shortfall = paired_lower([fraction*gain-offer for gain, offer in zip(witness, gains, strict=True)], gain_tail)
                    cell[f'oracle_{target}'] = feasible > 0. and test >= 0.
                    cell[f'oracle_{target}_shortfall'] = feasible > 0. and shortfall > 0.
                cells.append(cell)
        return cells


def verdict(cells):
    primary = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
               if cell['qualified'] and cell['arm'] == ARMS[-1]}
    families = sorted({family for family, _, _ in primary})
    expected = set(product(families, (*REGIMES, *ADVERSE), PHASES))
    if len(families) != 3 or set(primary) != expected:
        raise ValueError('the qualification requires all frozen families, laws, and assessment clocks')
    improved = [(family, law) for family, law in product(families, REGIMES) if all(
        primary[family, law, clock]['paired_gain_lower'] >= LIFT
        and primary[family, law, clock]['gain_lower'] >= MIN_GAIN and primary[family, law, clock]['risk_pass']
        for clock in PHASES)]
    final = [primary[family, law, PHASES[-1]] for family, law in product(families, REGIMES)]
    ordinary = sum(cell['risk_pass'] for cell in final)
    preserved = sum(cell['paired_gain_lower'] >= PRESERVATION for cell in final)
    stationary = sum(primary[family, 'stationary', PHASES[-1]]['false_alarm_upper'] <= RISK for family in families)
    adverse = sum(primary[family, law, PHASES[-1]]['unconditional_pass'] for family, law in product(families, ADVERSE))
    refusal = sum(cell['control_pass'] for cell in cells if not cell['qualified'])
    joint = {target: sum(all(primary[family, law, phase]['risk_pass'] and primary[family, law, phase][f'oracle_{target}']
                            for phase in PHASES) for family, law in product(families, REGIMES)) for target in (80, 90)}
    component = len({family for family, _ in improved}) >= 2 and ordinary == preserved == 15 and stationary == 3 and adverse == 6 and refusal == 2
    return dict(conditions=15, improved=improved, final_ordinary_safety=ordinary, final_preservation=preserved,
                stationary_pass=stationary, adverse_safety_pass=adverse, control_pass=refusal,
                joint_80=joint[80], joint_90=joint[90], component_pass=component, passed=component and joint[80] == 15)
