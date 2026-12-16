"""Reuse audited recurrent structure after an alarm by testing command relabelings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import recurrent_failure_budget_development as service
from wide_transfer import recurrent_screen_evaluation as assessment
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.recurrent_failure_budget_receipts import verify
from wide_transfer.recurrent_global_screen import survey
from wide_transfer.recurrent_option_learning import GLOBAL_TARGET, SCREEN_RESETS, pressures
from wide_transfer.recurrent_reached_factorial_development import PANELS, fit
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_transfer import PHASES


NAMESPACE = 'disclosed-recurrent-rebind'
DRAWS = range(1843260, 1843268)
ARMS = 'fresh_fit', 'rebind_then_fit'
BASE = partial(fit, condition_on_reach=True)


def relabel(rules, allowed, fallback):
    commands = set(command for _, sequence in rules for command in sequence)
    variants = [rules]
    eligible = tuple(command for command in allowed if command != fallback)
    for left, right in combinations(eligible, 2):
        if left in commands or right in commands:
            mapping = {left: right, right: left}
            variants.append(tuple((key, tuple(mapping.get(command, command) for command in sequence))
                                  for key, sequence in rules))
    return [(f'rebound-{index}', policy) for index, policy in enumerate(dict.fromkeys(variants))]


class Rebind:
    """Remember a positively audited policy and do one bounded relabeling screen after its withdrawal."""

    def __init__(self, entry, base):
        self.entry, self.base = entry, base
        self.rules = None
        self.tried = False

    def admit(self, *args, **kwargs):
        accepted, evidence = self.entry(*args, **kwargs)
        if accepted is not None:
            self.rules = accepted[0][2]
            self.tried = False
        return accepted, evidence

    def propose(self, world, reference, capability, deadline, seed, floor, score):
        if self.rules is None or self.tried:
            return self.base(world, reference, capability, deadline, seed, floor, score)
        self.tried = True
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        start = reader.spent
        cap = world.interface.horizon+1
        allowance = max(0, (deadline-start)//4)
        if len(pressures(capability))*SCREEN_RESETS*cap > allowance:
            return self.base(world, reference, capability, deadline, seed, floor, score)
        candidates = relabel(self.rules, capability.allowed_commands, world.interface.fallback)
        compatible, status, offered = survey(world, reader, reference, capability, candidates, start+allowance, floor, score)
        charged = reader.spent-start
        meta = dict(rebind_charge=charged, rebind_options=len(candidates), rebind_surveyed=offered,
                    rebind_eligible=len(compatible))
        if status != 'complete' or compatible and compatible[0][0] >= GLOBAL_TARGET*(1.-floor):
            return compatible, status, dict(meta, rebind_selected=bool(compatible),
                                            start=start, global_charge=charged, feature_count=0,
                                            global_positive=0, fit_charge=0, scope_charge=0, rules=0)
        ranked, status, info = self.base(world, reference, capability, deadline, seed, floor, score)
        combined = tuple(sorted((*ranked, *compatible), reverse=True))
        info.update(meta, start=start, global_charge=info['global_charge']+charged,
                    rebind_selected=bool(combined and combined[0][1].startswith('rebound-')))
        return combined, status, info


def metered(native, reference, seed, floor, score, arm, **kwargs):
    if arm == ARMS[0]:
        return service.run(native, reference, seed, floor, score, arm, **kwargs)
    memory = Rebind(service.short_admission, kwargs['build'])
    with patch.object(service, 'short_admission', memory.admit):
        return service.run(native, reference, seed, floor, score, arm, **dict(kwargs, build=memory.propose))


def evaluate(identity, *, arms=ARMS, runner=metered):
    index, family, law, draw = identity
    panel = PANELS[index]
    evaluation = assessment.Evaluation(NAMESPACE, panel.FAMILIES, panel.regimes, panel.Episodes, panel.reference,
                                       panel.witness, panel.enforced_floor, panel.raw_return, panel.ceiling)
    with patch.multiple(assessment, ARMS=arms, BUILDERS=dict.fromkeys(arms, BASE), run=runner):
        row = evaluation.case(family, law, draw)
    spec = panel.FAMILIES[family]
    world = panel.Episodes(family, law, row['switch'], f'rebind-verify:{family}:{law}:{draw}')
    try:
        contract = world.pressure_capability()
    finally:
        world.close()
    first = [row['arms'][arm]['receipt']['attempts'][:1] for arm in arms]
    if any(entry != first[0] for entry in first[1:]):
        raise ValueError('relabeling is available only after a completed positive initial audit')
    for ledger in row['arms'].values():
        verify(ledger['receipt'], contract, spec.baseline, spec.horizon+1, f'{NAMESPACE}:{family}:{draw}', assessment.INTERVALS, True)
    return row, evaluation


def case(identity):
    _, family, law, draw = identity
    row, evaluation = evaluate(identity)
    reference = evaluation.families[family].baseline
    for arm, ledger in row['arms'].items():
        proof = ledger['receipt']
        for phase, clock in zip(PHASES, row['clocks'], strict=True):
            score = ledger['scores'][phase]
            attempts = [entry for entry in proof['attempts'] if entry['finish'] <= clock]
            rebound = [entry for entry in attempts if entry['fitted'].get('rebind_charge')]
            yield dict(family=family, law=law, draw=draw, arm=arm, phase=phase, clock=clock, switch=row['switch'],
                       gain=(score['offered_value']-reference)/(row['ceiling']-reference),
                       operation=score['operation'], active=score['active'], fresh_loss=score['offered_harm'],
                       live_loss=any(time <= clock for time in ledger['live_losses']),
                       tested_rebind=bool(rebound), rebind_charge=sum(entry['fitted']['rebind_charge'] for entry in rebound),
                       approved_rebound=any(entry['approved'] and entry['fitted']['rebind_selected'] for entry in rebound),
                       **score['stages'])


def materialize(identity):
    return list(case(identity))


def report(output, workers):
    roster = [(index, family, law, draw) for index, panel in enumerate(PANELS)
              for family, spec in panel.FAMILIES.items() if spec.qualified
              for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outcomes = [row for batch in pool.map(materialize, roster, chunksize=2) for row in batch]
    write_csv(output, outcomes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    report(**vars(parser.parse_args()))
