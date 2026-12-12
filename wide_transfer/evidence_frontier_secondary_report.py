"""Compare complete archived returns with deterministic expected oracle ceilings."""

import argparse
from csv import DictReader
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import evidence_frontier_panel as design
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import EARLY, RECOVERY, TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.oracle_bracket import compare
from wide_transfer.oracle_gap import index
from wide_transfer.study import ALPHA_GAIN, ticket_at


def records(source, family, seal):
    summaries = {}
    expected = {(law, draw) for law in design.regimes(family) for draw in DRAWS}
    count = design.SHARDS[family]
    for part in range(count):
        shard, = source.rglob(f"{family}-{part}.jsonl.gz")
        _, rows = verified_shard(shard, seal)
        registered = set(DRAWS[part::count])
        for row in rows:
            key = row["regime"], row["draw"]
            if row["family"] != family or key not in expected or key in summaries or row["draw"] not in registered:
                raise ValueError("a secondary comparison received an unregistered draw")
            learned = row["learner"]
            clock = row["clock"]
            if (learned["spent"] != TOTAL or learned["blocked"]
                    or not row["switch"] + EARLY <= clock["time"] <= row["cutoff"]
                    or clock["policy"] != ticket_at(learned["tickets"], clock["time"])):
                raise ValueError("a secondary comparison received an invalid recovery checkpoint")
            final = row["checkpoints"][str(RECOVERY)]
            summaries[key] = (clock["value"], final["value"], row["attainable_oracle"]["lower"],
                              clock["policy"] is not None, final["policy"] is not None)
    if summaries.keys() != expected:
        raise ValueError("the secondary comparison needs the complete frozen cohort")
    return summaries


def report(source, primary, bounds, output):
    original, secondary = index(primary), index(bounds)
    link_information = bounds.with_name("evidence-frontier-link-information.csv")
    masked = {}
    with link_information.open(newline="") as input_file:
        for row in DictReader(input_file):
            key = row["family"], row["regime"]
            masked[key] = min(masked.get(key, 1.0), float(row["oracle_upper"]))
    converted = []
    tail = ALPHA_GAIN / (3 * 2 * 2 * len(secondary))
    seal = design.lock()
    for family in dict.fromkeys(env for env, _ in secondary):
        observations = records(source, family, seal)
        n = len(DRAWS)
        floor = design.FAMILIES[family].baseline
        for law in design.regimes(family):
            full_information_upper = float(secondary[family, law]["oracle_upper"])
            upper = min(full_information_upper, masked.get((family, law), 1.0))
            official = original[family, law]
            contrast = [observations[law, draw] for draw in DRAWS]
            controls = [sample[2] for sample in contrast]
            for clock, column in (("clock", 0), ("final", 1)):
                payouts = [sample[column] for sample in contrast]
                for target in (80, 90):
                    threshold = target / 100
                    feasible = compare(payouts, controls, [1.] * n, floor, threshold, tail)
                    alternate = compare(payouts, [floor] * n, [upper] * n, floor, threshold, tail)
                    ceiling_margin = compare(payouts, [floor] * n, [1.] * n, floor, threshold, tail).target_margin_lower
                    converted.append(dict(
                        family=family, regime=law, checkpoint=clock, gain_target=target, draws=n,
                        original_registered_pass=official[f"{clock}_oracle_{target}_pass"] == "True",
                        registered_risk_pass=official["risk_pass"] == "True", expected_oracle_upper=upper,
                        full_information_oracle_upper=full_information_upper,
                        observed_payout=mean(payouts), sample_oracle_fraction=(mean(payouts)-floor)/(upper-floor),
                        feasible_gain_lower=feasible.feasible_gain_lower, feasible_comparison_shortfall=feasible.shortfall,
                        ceiling_margin_at_secondary_tail=ceiling_margin,
                        relaxed_oracle_margin_lower=alternate.target_margin_lower,
                        relaxed_gain_pass=feasible.feasible_gain_lower > 0 and alternate.target_margin_lower >= 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, converted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--bounds", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    report(**vars(parser.parse_args()))
