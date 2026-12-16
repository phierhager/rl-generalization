"""Audit frequency thresholds and shortlist length on disclosed feedback logs."""

import argparse
from collections import Counter
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import feedback_role_panel as design
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import MAX_CUES, MIN_MATCHES, compile_program, nominate
from wide_transfer.feedback_cue_ranking import observed_entries
from wide_transfer.feedback_role_guard import ARMS
from wide_transfer.feedback_role_study import roster
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_repair_quality_development import LAWS


def summarize(source):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        world = design.Episodes(family, 'dynamics', 0, f'discovery-channel-check:{family}')
        try:
            expected = set(world.task.feedback_tokens)
            reference = DeadlineController(design.reference(world))
            horizon = world.interface.horizon
        finally:
            world.close()
        groups = {law: Counter() for law in LAWS}
        for shard in range(design.SHARDS[family]):
            _, records = verified_shard(source / f'{family}-{shard}.jsonl.gz', seal)
            identities = set(roster(design, family, shard))
            for row in records:
                identities.remove((row['family'], row['regime'], row['draw']))
                if row['regime'] not in groups:
                    continue
                outcome = row['arms'][ARMS[1]]
                repair = outcome['repair']
                if repair is None or repair['start'] < row['switch']:
                    continue
                counter = groups[row['regime']]
                counter['post_edit_fits'] += 1
                active = live_at(outcome['timeline'], row['clocks'][1]) is not None
                counter['active_fits'] += active
                evidence = repair['feedback']
                if evidence is None:
                    continue
                counter['active_with_feedback' if active else 'inactive_with_feedback'] += 1
                base = compile_program(reference, repair['parent'], horizon)
                counts, order = observed_entries(evidence['discovery'], base, evidence['start'])
                original = tuple(cue for cue in order if counts[cue] >= MIN_MATCHES)[:MAX_CUES]
                if nominate(evidence['discovery'], base, evidence['start']) != original or original != tuple(evidence['cues']):
                    raise ValueError('the archived nominations did not replay')
                weakest = min(counts[cue] for cue in expected)
                for cohort in ('all', 'active') if active else ('all',):
                    counter[f'{cohort}_some_expected_cue_missing_from_log'] += weakest == 0
                    counter[f'{cohort}_some_expected_cue_on_one_reset'] += weakest == 1
                    counter[f'{cohort}_some_expected_cue_on_two_resets'] += weakest == 2
                    counter[f'{cohort}_both_expected_cues_seen_three_times'] += weakest >= 3
                    for minimum in range(1, MIN_MATCHES + 1):
                        nominees = tuple(cue for cue in order if counts[cue] >= minimum)[:MAX_CUES]
                        counter[f'{cohort}_both_threshold_{minimum}'] += expected.issubset(nominees)
                    counter[f'{cohort}_both_expected_cues_rank_top_4'] += expected.issubset(order[:4])
            if identities:
                raise ValueError('the original source omitted a registered identity')
        yield from (dict(family=family, law=law, **counter) for law, counter in groups.items())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(summarize(args.source)))
