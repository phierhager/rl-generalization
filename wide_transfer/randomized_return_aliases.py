"""Match neutral fitting histories and later approvals across disclosed pressure laws."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import randomized_return_rules as learner
from wide_transfer import randomized_return_rules_study as study


def observations(root):
    conditions = defaultdict(dict)
    for shard in sorted(root.glob('*.jsonl.gz')):
        with gzip.open(shard, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['family'] == study.design.REFUSAL:
                    continue
                key, draw = (row['family'], row['law']), row['draw']
                if draw in conditions[key]:
                    raise ValueError('a matched fit draw appeared twice')
                conditions[key][draw] = row
    for family in study.PROTECTED:
        comparisons = [('aliased', 'misdirected')]
        if family == study.design.tasks.CHAMBER:
            comparisons.extend([('dynamics', 'aliased'), ('dynamics', 'misdirected')])
        for reference, compared in comparisons:
            first, second = conditions[family, reference], conditions[family, compared]
            if set(first) != set(study.DRAWS) or set(second) != set(study.DRAWS):
                raise ValueError('the alias comparison requires both complete matched rosters')
            yield compare(family, reference, compared, [(first[draw], second[draw]) for draw in study.DRAWS])


def compare(family, reference, compared, paired):
    matched, same_policy = [], 0
    for first, second in paired:
        if first['fitting']['fitting_sha256'] != second['fitting']['fitting_sha256']:
            continue
        first_policy = first['arms'][learner.HISTORY]
        compared_policy = second['arms'][learner.HISTORY]
        matched.append((first_policy, compared_policy, second['arms'][learner.SHADOW]))
        same_policy += first_policy['policy_sha256'] == compared_policy['policy_sha256']
    approvals = [pair for pair in matched if pair[0]['approved']]
    return dict(family=family, first_law=reference, comparison_law=compared, paired_draws=len(paired),
                identical_neutral_fitting=len(matched), identical_proposals=same_policy,
                first_law_releases=sum(pair[0]['approved'] for pair in matched),
                comparison_directed_rejections=sum(bool(pair[1]['sentinel_status']) for pair in matched),
                comparison_releases=sum(pair[1]['approved'] for pair in matched),
                comparison_candidate_only_releases=sum(pair[2]['approved'] for pair in matched),
                among_first_releases_directed_rejections=sum(bool(pair[1]['sentinel_status']) for pair in approvals),
                among_first_releases_comparison_releases=sum(pair[1]['approved'] for pair in approvals),
                among_first_releases_candidate_only=sum(pair[2]['approved'] for pair in approvals))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('verified_sources', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    options = parser.parse_args()
    write_csv(options.output, list(observations(options.verified_sources)))
