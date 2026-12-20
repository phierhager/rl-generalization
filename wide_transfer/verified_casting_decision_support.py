"""Measure raw and projected support for independently assessed signed casting policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_checked_inventory_scope_runner as inventory
from wide_transfer import live_inventory_scope_transfer_external as design
from wide_transfer import live_inventory_scope_transfer_external_tasks as tasks
from wide_transfer.checked_inventory_readout import Layout
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.scope_monitor_tasks import KEEP, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verified_native_routing_support import signature


TASK, CORE = tasks.CoProductCasting, inventory.parent.learner.live
LAYOUT = Layout(TASK.idle, TASK.unit, TASK.radix, TASK.axes, TASK.charge, TASK.stages)
FIT_STAGES = 'group_stage_scout', 'repeated_group_stage_fit'
ASSESSMENTS, PER_LAW = 16, 8


def productive_moves(tape, law):
    words, commands = tape
    for word, command in zip(words[:-1], commands, strict=True):
        if command == KEEP or command not in TASK.commands:
            continue
        decoded = TASK.decode_observation(word) if law == 'observation' else word
        public = LAYOUT.decode(decoded)
        if public is None:
            continue
        physical = DRIVE[command == SECURE] if law == 'actions' and command in DRIVE else command
        stock, remaining = TASK.cast(public.stock, public.budget, public.context, public.phase, physical, law)
        if stock == public.stock:
            continue
        role = public.context, public.phase, physical
        change = tuple(new - old for new, old in zip(stock, public.stock, strict=True))
        effect = role, (public.budget - remaining, change)
        yield (word, command), effect, public, (stock, remaining)


def supported(tapes):
    raw, effects = set(), set()
    for tape, law in tapes:
        for decision, effect, _, _ in productive_moves(tape, law):
            raw.add(decision)
            effects.add(effect)
    return raw, effects


def replay(expected):
    family, law, draw = (expected[key] for key in ('family', 'law', 'draw'))
    arm = design.study.PRIMARY
    probes, approvals = [], []
    original = CORE.evidence.Trials.sample

    def capture(trials, actor, stage):
        start = trials.world.spent
        result = original(trials, actor, stage)
        if result is not None:
            tape = CORE.evidence.words_and_commands(result[0], include_terminal=True)
            probes.append((start, trials.world.spent, stage, tape))
        return result

    class Attempt(inventory.Attempt):
        def admitted(self, live, candidate, proof, ordinary, floor):
            super().admitted(live, candidate, proof, ordinary, floor)
            approvals.append(candidate[2])

    with patch.object(CORE.evidence.Trials, 'sample', capture), patch.object(inventory, 'Attempt', Attempt):
        header, trace = inventory.collect(design, (family, law, draw), arm, design.study.NAMESPACE)
    if header != {key: value for key, value in expected.items() if key != 'arms'} or signature(trace) != signature(expected['arms'][arm]):
        raise ValueError('the replay must match its original authenticated casting history')
    admitted = [trial for trial in trace['trials'] if trial['approval']]
    if len(admitted) != len(approvals):
        raise ValueError('each live approval needs its original serialized policy')
    score = trace['scores']['final']
    base = dict(family=family, law=law, draw=draw, signed_gain=score['gain'],
                signed_trace=signature(trace), active=score['active'])
    if not score['active']:
        return base
    change, final = header['switch'], header['clocks']['final']
    finish, index = max((trial['finish'], i) for i, trial in enumerate(admitted) if trial['finish'] <= final)
    rules = approvals[index]
    projected = inventory.projected(rules)
    effects = inventory.unpack(rules[0][0][2]).plans.effects if projected else None
    offers = [(tape, law if law == 'stationary' or start >= change else 'stationary')
              for start, end, _, tape in probes
              if end <= finish and (law == 'stationary' or end <= change or start >= change)]
    current_fit = [(tape, law) for start, end, stage, tape in probes
                   if end <= finish and stage in FIT_STAGES and start >= admitted[index]['start']
                   and (law == 'stationary' or start >= change)]
    raw, observed = supported(offers)
    current_raw, current_effects = supported(current_fit)

    world = design.Episodes(family, law, 0, f'casting-support-diagnostic-dec20:{law}:{draw}')
    totals = dict(productive=0, novel_raw=0, novel_effect=0, novel_current_raw=0,
                  novel_current_effect=0, projected_matches=0, projected_contradictions=0)
    gains = []
    try:
        scoped = world.pressure_capability()
        candidate = inventory.restore(CORE.boundary.PORTFOLIO_RESTORE, DeadlineController(design.reference(world)),
                                      world.interface.horizon, rules, evidence=True)
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        for _ in range(ASSESSMENTS):
            trial, payout, _, valid = authenticated_reset(world, reader, candidate, scoped.catalogue.ordinary,
                                                          world.baseline, lambda _: world.raw)
            if not valid or payout < world.baseline:
                raise ValueError('protected independent casting assessments must preserve their floor')
            gains.append((payout - world.baseline) / (design.ceiling(family, law) - world.baseline))
            tape = CORE.evidence.words_and_commands(trial, include_terminal=True)
            for decision, effect, public, after in productive_moves(tape, law):
                totals['productive'] += 1
                totals['novel_raw'] += decision not in raw
                totals['novel_effect'] += effect not in observed
                totals['novel_current_raw'] += decision not in current_raw
                totals['novel_current_effect'] += effect not in current_effects
                if effects is not None:
                    possible = effects.next_states(public.context, public.phase, decision[1], public.stock,
                                                   public.budget, KEEP)
                    totals['projected_matches'] += after in possible
                    totals['projected_contradictions'] += after not in possible
    finally:
        world.close()
    return dict(base, inventory_program=projected, assessment_gain=mean(gains), assessments=ASSESSMENTS,
                current_fit_resets=len(current_fit), offer_resets=len(offers), **totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    draws = design.study.DRAWS[:PER_LAW]
    selected = [row for row in freshness.verified_rows(design, args.verified_report)
                if row['family'] == tasks.CASTING and row['law'] in design.REGIMES and row['draw'] in draws]
    if {(row['law'], row['draw']) for row in selected} != {(law, draw) for law in design.REGIMES for draw in draws}:
        raise ValueError('the support audit needs the first eight identities under every ordinary law')
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        write_csv(args.output, list(executor.map(replay, selected)))
