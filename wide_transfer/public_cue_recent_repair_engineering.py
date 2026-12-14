"""Check the interaction cost of reusing ordinary protected cue histories."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from random import Random
from unittest.mock import patch

from wide_transfer import public_cue_transfer as method
from wide_transfer import public_cue_transfer_evaluation as scorer
from wide_transfer import public_cue_transfer_external_panel as design


live, core = scorer.live, method.service.service
admission = method.service.admission
FAMILY = design.tasks.TELEGRAPH
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions', 'aliased', 'misdirected'
STAGES = {
    'history': (range(2055750, 2055756), ('frozen', 'short_audit', 'recent_histories'), 'disclosed-telegraph-repair-cost'),
    'recoding': (range(2055780, 2055788), ('frozen', 'recent_histories', 'recoded_start'), 'disclosed-telegraph-start-role'),
}
REBIND, ADMITTED = method.Learner.rebind, method.Learner.admitted
ENTRY, VERIFY, PAIR = admission.short_admission, admission.verify_admission, core.authenticated_pair


def start_role(paths, old):
    fit, check = (Counter(path[0] for path in paths[fold::2]) for fold in (0, 1))
    new = Counter({word: count for word, count in fit.items() if word not in old})
    pair = tuple(sorted(word for word, _ in new.most_common(2)))
    if len(pair) < 2:
        return ()
    for cohort in (fit, check):
        if min(cohort[word] for word in pair) < 1 or sum(cohort[word] for word in pair) < .75 * cohort.total():
            return ()
    return pair


def collect(law, change, seed, arm):
    world = design.Episodes(FAMILY, law, change, f'{seed}:world')
    histories = deque(maxlen=8)
    released = False

    def paired(native, checked, baseline, actor, mode, order, score, floor):
        result = PAIR(native, checked, baseline, actor, mode, order, score, floor)
        episode, payout, _, _, proofs = result
        if (episode is not None and payout >= floor and all(okay for _, okay in proofs)
                and mode == native.pressure_capability().catalogue.ordinary):
            histories.append(method.previous.words_and_commands(episode)[0])
        return result

    def rebind(learner, trials, reference, capability, current_seed):
        if arm in ('recent_histories', 'recoded_start') and len(histories) == histories.maxlen:
            old, binding, gap, shape, anchor = learner.cue_archive
            paths = tuple(histories)
            pair, evidence = method.match_role(paths, old, shape)
            if not pair and arm == 'recoded_start' and learner.established_start:
                pair = start_role(paths, old)
                if pair:
                    evidence = 'matched_role_start'
            _, legal = learner.ready_commands(reference, capability)
            if pair and all(command in legal for command in binding) and (gap is None or gap in legal):
                learner.source_paths = paths
                with patch.object(trials.world, 'discovery_scope', True):
                    answer = learner.quick_query(trials, reference, current_seed, pair, binding, gap, anchor)
                if answer or not trials.clean:
                    return answer, f'{evidence}_replayed'
        return REBIND(learner, trials, reference, capability, current_seed)

    def admitted(learner, candidate, proof, ordinary, floor):
        ADMITTED(learner, candidate, proof, ordinary, floor)
        saved, paths = learner.cue_archive, learner.source_paths
        learner.established_start = bool(saved and paths and all(
            sum(path[0] in saved[0] for path in paths[fold::2]) >= .9 * len(paths[fold::2]) for fold in (0, 1)))

    def certify(*args, **kwargs):
        nonlocal released
        repeats = 6 if released and arm != 'frozen' else live.STRESS
        with patch.object(admission.admission, 'RESET_REPEATS', repeats):
            ticket, record = ENTRY(*args, **kwargs)
        if repeats != live.STRESS:
            record['engineering_repeats'] = repeats
        released |= ticket is not None
        if ticket is not None:
            histories.clear()
        return ticket, record

    def verify(record, *args):
        with patch.object(admission.admission, 'RESET_REPEATS', record.get('engineering_repeats', live.STRESS)):
            return VERIFY(record, *args)

    try:
        with (patch.object(core, 'authenticated_pair', paired),
              patch.multiple(method.Learner, rebind=rebind, admitted=admitted),
              patch.multiple(admission, short_admission=certify, verify_admission=verify), live.fault_clock(world)):
            return method.run(world, design.reference(world), seed, world.baseline, lambda _: world.raw,
                              memory=True, reuse=True, challenge=True)
    finally:
        world.close()


def case(identity):
    stage, law, draw = identity
    _, arms, namespace = STAGES[stage]
    seed = f'{namespace}:{draw}'
    random = Random(f'{seed}:clock')
    change = random.randint(*live.EDIT)
    clocks = dict(early=change + random.randint(*live.EARLY), sampled=change + random.randint(*live.LATE),
                  final=change + live.WIDTH)
    outcomes, initial = {}, []
    for arm in arms:
        log = collect(law, change, seed, arm)
        initial.append(log['attempts'][:1])
        with patch.object(live, 'score', lambda family, law, seed, rules: scorer.score(design, family, law, seed, rules)):
            summary = live.summarize(FAMILY, law, seed, log, change, clocks)
        summary.update(cumulative=method.service.clock_gain(log, change, clocks['final'], .75),
                       roles=[attempt['fitted'].get('archive_role') for attempt in log['attempts']],
                       audit_charges=[attempt['finish'] - attempt['audit']['start'] for attempt in log['attempts']])
        outcomes[arm] = summary
    if initial[0] != initial[1] or initial[0] != initial[2]:
        raise ValueError('the engineering comparison must keep the common initial certificate')
    return dict(law=law, draw=draw, outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    draws, _, _ = STAGES[args.stage]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for row in workers.map(case, product((args.stage,), LAWS, draws)):
            print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
