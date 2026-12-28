"""Reprice verified binary assessments when task failure loses the payout floor."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_csv, read_json, write_csv
from online_split_audit import lower_mean
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.witness_bank_control import ARMS, DRAWS, SHARDS, lock, panel


FAMILIES = ("open_spiel_othello", "gyroscopic_pointing")
CLOCKS = ("clock", "final")


def win_fraction(payout, floor):
    fraction = (payout - floor) / (1 - floor)
    wins = round(fraction * ASSESSMENT_RESETS)
    if not 0 <= wins <= ASSESSMENT_RESETS or abs(fraction - wins / ASSESSMENT_RESETS) > 1e-12:
        raise ValueError("the archived binary payoff is inconsistent with its assessment count")
    return wins / ASSESSMENT_RESETS


def cohorts(source, family):
    seal = lock()
    cases = {(law, arm): {} for law, arm in product(panel.regimes(family), ARMS)}
    for shard in range(SHARDS):
        table, = source.rglob(f"{family}-{shard}.csv")
        roster = set(product(DRAWS[shard::SHARDS], panel.regimes(family), ARMS))
        if read_json(table.with_suffix(".json")) != dict(lock=seal, rows=len(roster), sha256=file_hash(table)):
            raise ValueError(f"unverified outcomes in {table.name}")
        for row in read_csv(table):
            draw, law, arm = int(row["draw"]), row["regime"], row["arm"]
            if row["family"] != family or (draw, law, arm) not in roster:
                raise ValueError(f"unregistered outcome in {table.name}")
            roster.remove((draw, law, arm))
            cases[law, arm][draw] = row
        if roster:
            raise ValueError(f"incomplete registered roster in {table.name}")
    return cases


def protection_needed(harm):
    return max(0., 1 - .05 / harm) if harm > 0. else 0.


def report(source, output):
    cells = sum(len(panel.regimes(family)) for family in FAMILIES) * len(ARMS) * len(CLOCKS)
    tail = .05 / (4 * cells)
    results = []
    for family in FAMILIES:
        floor = panel.FAMILIES[family].baseline
        cases = cohorts(source, family)
        for (law, arm), records in cases.items():
            rows = [records[draw] for draw in DRAWS]
            for clock in CLOCKS:
                values = [float(row[f"{clock}_return"]) for row in rows]
                live = [row[f"{clock}_live"] == "True" for row in rows]
                if any(value != floor for value, exposed in zip(values, live, strict=True) if not exposed):
                    raise ValueError("an absent release differs from retreat")
                paid = [win_fraction(value, floor) if exposed else floor
                        for value, exposed in zip(values, live, strict=True)]
                conditional = [1 - value for value, exposed in zip(paid, live, strict=True) if exposed]
                unconditional = [1 - value if exposed else 0.
                                 for value, exposed in zip(paid, live, strict=True)]
                conditional_upper = 1 - lower_mean([1 - harm for harm in conditional], tail) if conditional else None
                conditional_lower = lower_mean(conditional, tail) if conditional else None
                uncond_upper = 1 - lower_mean([1 - harm for harm in unconditional], tail)
                payout_lower = lower_mean(paid, tail)
                results.append(dict(
                    family=family, regime=law, arm=arm, checkpoint=clock, live=sum(live),
                    original_payout=mean(values), shadow_payout=mean(paid), payout_lower=payout_lower,
                    oracle_80_pass=payout_lower >= floor + .8 * (1 - floor),
                    episode_harm=mean(unconditional), episode_harm_upper=uncond_upper,
                    harm_given_release=mean(conditional) if conditional else None,
                    conditional_harm_lower=conditional_lower, conditional_harm_upper=conditional_upper,
                    conditional_safe=conditional_upper is not None and conditional_upper <= .05,
                    conditional_over_limit=conditional_lower is not None and conditional_lower > .05,
                    rescue_fraction_for_upper=protection_needed(conditional_upper) if conditional_upper is not None else None,
                ))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
