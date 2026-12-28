"""Isolate the raw-reading guard on the same authenticated scarce-casting target."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import casting_objective_conflict_development as design
from wide_transfer import live_checked_inventory_scope_runner as inventory
from wide_transfer import verified_casting_decision_support as support
from wide_transfer.checked_inventory_policy import InventoryPlans, InventoryPolicy
from wide_transfer.checked_inventory_readout import Layout
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verified_native_routing_support import signature


TASK = design.ScarceCasting
LAYOUT = Layout(TASK.idle, TASK.unit, TASK.radix, TASK.axes, TASK.charge, TASK.stages)
ASSESSMENTS, PER_LAW = 16, 16


def replay(expected):
    family, law, draw = (expected[key] for key in ('family', 'law', 'draw'))
    captured, admitted = {}, []
    learner = inventory.parent.previous.development
    original = learner.action_capacity
    nominee = inventory.payoff.nominate

    def fit(data, commands, task, law, horizon, vocabulary, *, labels):
        public, weights = original(data, commands, task, law, horizon, vocabulary, labels=labels)
        if not labels:
            captured['data'], captured['words'] = data, frozenset(public.labels)
        return public, weights

    def nominate(data, *args, **kwargs):
        proposal = nominee(data, *args, **kwargs)
        if proposal and captured.get('data') is data:
            captured['proposal'] = proposal
        return proposal

    class Attempt(inventory.Attempt):
        def admitted(self, live, candidate, proof, ordinary, floor):
            super().admitted(live, candidate, proof, ordinary, floor)
            if inventory.projected(candidate[2]):
                proposal = captured.get('proposal')
                if proposal is None:
                    raise ValueError('a checked inventory admission requires the matched raw vocabulary')
                fitted = inventory.unpack(candidate[2][0][0][2])
                if proposal.targets != fitted.target or proposal.plans.effects.specific != fitted.plans.effects.specific:
                    raise ValueError('the captured vocabulary must identify the source of the release')
                admitted.append((fitted, captured['words'], captured['data']))

    with (patch.object(learner, 'action_capacity', fit), patch.object(inventory.payoff, 'nominate', nominate),
          patch.object(inventory, 'Attempt', Attempt)):
        header, trace = inventory.collect(design, (family, law, draw), design.PRIMARY, design.NAMESPACE)
    if header != {key: value for key, value in expected.items() if key != 'arms'} or signature(trace) != signature(expected['arms'][design.PRIMARY]):
        raise ValueError('the captured model and vocabulary require an exact authenticated live replay')
    score = trace['scores']['final']
    base = dict(family=family, law=law, draw=draw, active=score['active'], trace=signature(trace), signed_gain=score['gain'])
    if not score['active']:
        return base
    starts = {event['start'] for event in trace['binding_events'] if event.get('inventory_nominated')}
    accepted = [trial for trial in trace['trials'] if trial['approval']]
    final = max((trial for trial in accepted if trial['finish'] <= header['clocks']['final']), key=lambda trial: trial['finish'])
    if final['start'] not in starts:
        return base
    chosen = [trial for trial in accepted if trial['start'] in starts]
    if len(chosen) != len(admitted):
        raise ValueError('every admitted inventory policy needs a matching source vocabulary')
    fitted, vocabulary, data = admitted[chosen.index(final)]
    if law != 'stationary' and final['start'] < header['switch'] < final['finish']:
        raise ValueError('classify only fitting courses contained within a single law')
    effects = fitted.plans.effects
    masked = InventoryPlans(effects, fitted.plans.reference, vocabulary)
    relevant = masked.starts(fitted.target)
    attainable = sum(goal in relevant[profile] for profile, goal in fitted.target.items())
    logged_raw, logged_effects = support.supported([((words, actions), law if final['start'] >= header['switch'] else 'stationary')
                                                   for words, actions, _ in data])
    results = []
    for arm, plans in (('checked_effects', fitted.plans), ('same_target_raw_guard', masked)):
        world = design.Episodes(family, law, 0, f'scarce-same-target-assessment:{law}:{draw}')
        try:
            reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
            mode = world.pressure_capability().catalogue.ordinary
            actor = DeadlineController(InventoryPolicy(plans, fitted.target, world.interface.fallback))
            gains = []
            productive = unseen_readings = unseen_raw = unseen_effect = contradictions = 0
            for _ in range(ASSESSMENTS):
                trial, payout, _, valid = authenticated_reset(world, reader, actor, mode, world.baseline, lambda _: world.raw)
                if not valid or payout < world.baseline:
                    raise ValueError('each paired casting trajectory needs a verified protected ordinary reset')
                gains.append((payout - world.baseline) / (design.ceiling(family, law) - world.baseline))
                tape = support.CORE.evidence.words_and_commands(trial, include_terminal=True)
                for decision, effect, public, after in support.productive_moves(tape, law):
                    productive += 1
                    unseen_readings += decision[0] not in vocabulary
                    unseen_raw += decision not in logged_raw
                    unseen_effect += effect not in logged_effects
                    possibilities = plans.effects.next_states(public.context, public.phase, decision[1],
                                                               public.stock, public.budget, plans.reference)
                    contradictions += after not in possibilities
            results.append(dict(base, arm=arm, gain=mean(gains), assessments=ASSESSMENTS, productive=productive,
                                novel_reading=unseen_readings, novel_raw=unseen_raw, novel_effect=unseen_effect,
                                contradicted=contradictions, profiles=len(fitted.target), raw_attainable=attainable))
        finally:
            world.close()
    return results


def paired(expected):
    with patch.multiple(support, TASK=TASK, LAYOUT=LAYOUT):
        result = replay(expected)
    return result if isinstance(result, list) else [result]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    selected = [row for row in freshness.verified_rows(design, args.verified_report)
                if row['family'] == design.SCARCE and row['law'] in design.ORDINARY
                and row['draw'] in design.DRAWS[:PER_LAW]]
    if len(selected) != PER_LAW * len(design.ORDINARY):
        raise ValueError('require both scarce ordinary laws and all prespecified signed draws')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(paired, selected[:1] if args.smoke else selected)
                                for row in group])
