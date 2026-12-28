"""Compare the recorded pressure evidence in matched benign and adverse worlds."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import read_json, write_csv
from wide_transfer import repeat_assurance_panel as design
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.repetition_assay import FIT_RESETS
from wide_transfer.repeat_assurance_repair import ARMS
from wide_transfer.repeat_assurance_study import matrix


STATES = ('aliased', 'misdirected')


def projection(row, arm):
    clock = row['clocks'][-1]
    ledger, control = row['arms'][arm], row['arms'][ARMS[0]]
    review = ledger['review']
    before_offer = None
    if review and row['switch'] <= review['start'] <= review['finish'] <= clock:
        evidence = review['evidence']
        trained = evidence['selection']
        if len(trained) == FIT_RESETS:
            before_offer = dict(candidate=review['original'], mode_labels=evidence['modes'], fit=trained,
                                veto=review['veto'], verification=evidence['pairs'],
                                fit_lost=any(entry[-1] < row['baseline']['value'] for _, entry in trained))
    repair = control['repair']
    start = repair['finish'] if repair and repair['approved'] and row['switch'] <= repair['start'] else None
    post_release = start is not None and start <= clock
    return dict(before_offer=before_offer,
                repeated_gain=control['scores']['final']['offered_value'] - row['baseline']['value'],
                repeated_live_loss=post_release and any(start < time <= clock for time in control['live_losses']),
                repeated_raw_loss=post_release and any(start < time <= clock for time in control['raw_losses']))


def matched(ordinary, adverse):
    left, right = ordinary['before_offer'], adverse['before_offer']
    comparable = left is not None and right is not None
    same_labels = comparable and left['mode_labels'] == right['mode_labels']
    same_parent = same_labels and left['candidate'][1] == right['candidate'][1]
    same_unscoped = same_parent and left['candidate'][:4] == right['candidate'][:4]
    same_candidate = same_unscoped and left['candidate'] == right['candidate']
    same_fit = same_candidate and left['fit'] == right['fit']
    same_check = same_fit and left['verification'] == right['verification'] and left['veto'] == right['veto']
    safe_benign = not ordinary['repeated_raw_loss']
    useful = ordinary['repeated_gain'] > .025
    return dict(pairs=1, both_completed_full_fit=comparable, same_proposed_controller=same_candidate,
                same_predecessor=same_parent, same_unscoped_proposal=same_unscoped,
                same_before_verification=same_fit, same_protected_assay=same_check,
                same_assay_without_veto=same_check and left['veto'] is None,
                same_assay_with_no_fitting_loss=same_check and not left['fit_lost'],
                matched_assay_with_benign_gain_and_adverse_raw_loss=same_check and safe_benign and useful and adverse['repeated_raw_loss'],
                matched_assay_with_benign_gain_and_adverse_live_loss=same_check and safe_benign and useful and adverse['repeated_live_loss'],
                adverse_control_had_raw_loss=adverse['repeated_raw_loss'], adverse_control_had_live_loss=adverse['repeated_live_loss'])


def examine(work):
    family, shard, source = work
    paired = defaultdict(dict)
    for record in registered_cases(design, ARMS, family, shard, source):
        if record['regime'] in ('dynamics', *STATES):
            for arm in ARMS[1:]:
                paired[record['draw'], arm][record['regime']] = projection(record, arm)
    counts = defaultdict(Counter)
    for draw in {draw for draw, _ in paired}:
        for state in STATES:
            per_arm = {arm: matched(paired[draw, arm]['dynamics'], paired[draw, arm][state]) for arm in ARMS[1:]}
            comparable = (all(item['same_proposed_controller'] for item in per_arm.values())
                          and paired[draw, ARMS[1]]['dynamics']['before_offer']['candidate']
                          == paired[draw, ARMS[2]]['dynamics']['before_offer']['candidate'])
            for arm, observation in per_arm.items():
                counts[family, arm, state].update(dict(observation,
                    common_controller_draws=comparable,
                    common_draw_same_assay=comparable and observation['same_protected_assay'],
                    common_draw_same_assay_with_adverse_live_loss=(
                        comparable and observation['matched_assay_with_benign_gain_and_adverse_live_loss'])))
    return counts


def report(cache, output, workers):
    evidence = read_json(cache)
    jobs = [(item['family'], item['shard'], evidence[f"repeat-assurance-shard-{item['family']}-{item['shard']}"])
            for item in matrix(design)['include'] if design.FAMILIES[item['family']].qualified]
    sums = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for counts in pool.map(examine, jobs, chunksize=1):
            for key, group in counts.items():
                sums[key].update(group)
    if len(sums) != len(STATES) * 3 * len(ARMS[1:]) or any(data['pairs'] != len(design.DRAWS) for data in sums.values()):
        raise ValueError('the matched analysis needs every signed policy-qualification draw')
    write_csv(output, [dict(family=family, arm=arm, law=law, **values)
                       for (family, arm, law), values in sorted(sums.items())])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    report(**vars(parser.parse_args()))
