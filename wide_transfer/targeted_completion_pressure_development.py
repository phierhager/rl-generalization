"""Use failing candidate trajectories to narrow the next protected challenge."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from math import log, sqrt
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import completion_direction_repair_development as prior
from wide_transfer import merge_completion_development as merge
from wide_transfer import triangulation_public_structure_development as split


MODES = ('exhaustive', 'targeted')
LAWS = ('latent_triple', 'latent_fourth')
WIDTH, MAX_REPAIRS = 3, 3


def observed_patterns(actions, width=WIDTH):
    return {program for i in range(len(actions) - width + 1)
            if min(program := actions[i:i + width]) >= 0}


def unresolved(audit):
    failed = [observed_patterns(commands) for value, _, commands in audit if value < 0.]
    clean = set().union(*(observed_patterns(commands) for value, _, commands in audit if value >= 0.))
    counts = Counter(pattern for patterns in failed for pattern in patterns - clean)
    candidates = tuple(sorted(counts, key=lambda pattern: (-counts[pattern], pattern)))
    return failed, candidates


def run_case(identity):
    family, law, draw = identity
    namespace = f'disclosed-targeted-completion-pressure:{family}:{draw}'
    rules, floor, fitting, status = prior.fit(family, namespace)
    if not rules:
        return [dict(family=family, law=law, draw=draw, arm=arm, fit_status=status, fit_charge=fitting,
                     base_audit_charge=0, probe_charge=0, probes=0, proof_rounds=0, repair_audit_charge=0,
                     unsupported=True, released=False, assessment_harms=0, oracle_gain=0.) for arm in MODES]
    _, _, (begin, _, commands, _, _, _) = rules[0][0]
    model = prior.SplitPattern if family == 'split' else prior.MergePattern
    legend = tuple(sorted(model.actions).index(command) - 1 for command in commands)

    @lru_cache(maxsize=512)
    def program(tape, barred):
        return prior.execute(rules, barred, tape)

    def trial(seed, barred, probe=None):
        actor = split.timed(begin, probe) if probe is not None else (
            lambda tape: program(tuple(tape), barred) if len(tape) == begin + 1 else None)
        _, applied, reward = split.run_trial(law, seed, actor, legend, process=model, pressure=(True, True))
        return reward - floor, len(applied), applied

    def audit(stage, barred):
        return [trial(f'{namespace}:{stage}:{index}', barred) for index in range(prior.AUDIT)]

    # Run the common two-command checks before the first fixed-policy audit.
    barred_pairs, pair_charge = set(), 0
    for index, pair in enumerate(product(range(3), repeat=2)):
        payout, charge, _ = trial(f'{namespace}:pair:{index}', frozenset(), pair)
        pair_charge += charge
        if payout < 0.:
            barred_pairs.add(tuple(commands[slot] for slot in pair))
    first = audit('initial-audit', frozenset(barred_pairs))
    results = []
    for arm in MODES:
        current, prohibited = first, frozenset(barred_pairs)
        tested = {}
        proof_rounds, repair_charge, probe_charge = 0, 0, 0
        unsupported = False
        maximum = MAX_REPAIRS if arm == 'targeted' else 1
        for round_index in range(maximum):
            failed, nominees = unresolved(current)
            if not failed:
                break
            available = nominees if arm == 'targeted' else tuple(product(range(3), repeat=WIDTH))
            for gram in available:
                if gram not in tested:
                    payoff, charge, _ = trial(f'{namespace}:probe:{gram}', prohibited, gram)
                    tested[gram] = payoff < 0.
                    probe_charge += charge
            recovered = {pattern for pattern, declined in tested.items() if declined}
            if any(not bag & recovered for bag in failed):
                unsupported = True
                break
            additions = {tuple(commands[item] for item in gram) for gram in recovered} - prohibited
            if not additions:
                unsupported = True
                break
            prohibited |= additions
            current = audit(f'repair-audit:{round_index}', prohibited)
            proof_rounds += 1
            repair_charge += sum(charge for _, charge, _ in current)
        values = [value for value, _, _ in current]
        release = not unsupported and min(values) >= 0. and (
            mean(values) > sqrt(log(20.) / (2 * prior.AUDIT)))
        witnessed = split.witness if family == 'split' else merge.witness
        gains, ceiling = [], []
        for i in range(prior.ASSESSMENT):
            seed = f'{namespace}:assessment:{i}'
            gain = trial(seed, prohibited)[0] if release else 0.
            gains.append(gain)
            ceiling.append(witnessed(law, seed) - floor)
        results.append(dict(family=family, law=law, draw=draw, arm=arm, fit_status=status, fit_charge=fitting,
                            base_audit_charge=sum(charge for _, charge, _ in first), pair_charge=pair_charge,
                            probe_charge=probe_charge, probes=len(tested), proof_rounds=proof_rounds,
                            repair_audit_charge=repair_charge, unsupported=unsupported, released=release,
                            assessment_harms=sum(gain < 0. for gain in gains), oracle_gain=sum(gains)/sum(ceiling),
                            final_triple_constraints=sum(len(pattern)==3 for pattern in prohibited)))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=24)
    parser.add_argument('--draw-base', type=int, default=443300)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as worker:
        identities = product(prior.FAMILIES, LAWS, range(args.draw_base, args.draw_base + args.draws))
        rows = [row for results in worker.map(run_case, identities) for row in results]
    write_csv(args.output, rows)
