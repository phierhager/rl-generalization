"""Compare live joint-reply repair strategies through arbitrary-time changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import clock_context_motion_service as motion
from wide_transfer import public_joint_reply_live_service as learner
from wide_transfer import randomized_motion_live_study as score


NAMESPACE = 'disclosed-live-joint-reply-repair'
FAMILY = score.fixed.TERNARY
LAWS = ('observation', 'dynamics', 'actions', 'objective', 'aliased', 'misdirected', 'stationary')
ARMS = ('incumbent', 'joint_cold', 'joint_archive', 'joint_archive_sequential')
BASE_SUMMARY = score.summarize


def summarize(design, family, law, seed, history, switch, clocks, width):
    result = BASE_SUMMARY(design, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(result['trials'], history['attempts'], strict=True):
        proof = attempt['fitted']
        trial.update(joint_reused=proof.get('joint_reply_reused'),
                     joint_expanded=proof.get('joint_reply_expanded'))
    return result


def case(identity):
    law, draw = identity
    records = []
    for arm in ARMS:
        def fit(self, *args):
            return learner.fit(self, *args, use_archive=arm != 'joint_cold', quick=arm == 'joint_archive_sequential')

        settings = {} if arm == 'incumbent' else dict(fit=fit, restore=learner.restore, restore_local=learner.restore_local,
                                                      admitted=learner.admitted, Renewal=learner.Renewal)
        with (patch.multiple(motion, **settings) if settings else patch.object(motion, 'fit', motion.fit),
              patch.multiple(score, ARMS=(score.PRIMARY,), NAMESPACE=NAMESPACE, summarize=summarize)):
            row = score.case((FAMILY, law, draw))
        record = row['arms'][score.PRIMARY]
        initial = record['trials'][0]
        repairs = [trial for trial in record['trials'][1:] if trial['route'] == learner.TAG and trial['approval']
                   and trial['start'] >= row['switch']]
        repaired = min(repairs, key=lambda trial: trial['finish'], default=None)
        records.append(dict(
            law=law, draw=draw, arm=arm, switch=row['switch'], initial_approval=bool(initial['approval']),
            joint_initial=initial['approval'] and initial['route'] == learner.TAG,
            joint_repair=bool(repaired), rebind=bool(repaired and repaired['joint_reused']),
            expanded=bool(repaired and repaired['joint_expanded']),
            edit_to_approval=repaired['finish']-row['switch'] if repaired else None,
            repair_fit=repaired['fit_charge'] if repaired else None,
            repair_audit=repaired['audit_charge'] if repaired else None,
            early=record['scores']['early']['gain'], final=record['scores']['final']['gain'],
            cumulative=record['cumulative_gain'], final_active=record['scores']['final']['active'],
            raw_loss=record['any_raw_loss'], exposed=record['exposed'],
            paid_loss=record['paid_loss'], scope=record['scope_failure'],
            alarms=len(record['alarms'])))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--laws', nargs='+', choices=LAWS, default=list(LAWS))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=5) as workers:
        identities = product(args.laws, range(args.first_draw, args.first_draw+args.draws))
        write_csv(args.output, [row for group in workers.map(case, identities) for row in group])
