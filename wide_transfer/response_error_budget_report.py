"""Check whether matched candidate-level scores order independent payouts."""

import argparse
from collections import defaultdict
from csv import DictReader
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.response_error_budget_development import DEPTHS, DRAWS, REGIMES, WORLDS


ARMS = ("command_response", "full_response")
METRICS = ("risk_ratio", "forecast_error", "raw_error", "coverage_distance", "disagreement")


def report(directory, output):
    rows = {}
    for path in sorted(directory.rglob("draws.csv")):
        with path.open(newline="") as source:
            for row in DictReader(source):
                identity = row["family"], row["regime"], int(row["draw"]), int(row["depth"]), row["arm"]
                if identity in rows:
                    raise ValueError("duplicate response error-budget outcome")
                rows[identity] = row
    if rows.keys() != set(product(WORLDS, REGIMES, DRAWS, DEPTHS, ARMS)):
        raise ValueError("the complete paired error-budget archive is required")
    groups = defaultdict(list)
    for family, regime, draw, depth in product(WORLDS, REGIMES, DRAWS, DEPTHS):
        left, right = (rows[family, regime, draw, depth, arm] for arm in ARMS)
        groups[family, regime, depth].append((left, right))
    ranking, crossing = [], []
    for (family, regime, depth), pairs in groups.items():
        compared = [(a, b) for a, b in pairs if a["new_value"] and b["new_value"]
                    and abs(float(a["new_value"]) - float(b["new_value"])) > 1e-9]
        shared = [(a, b) for a, b in compared if all(a[key] and b[key] for key in METRICS)]
        group = dict(family=family, regime=regime, depth=depth, n=len(pairs), payoff_differences=len(compared),
                     common_scores=len(shared))
        for metric in METRICS:
            available = [(a, b) for a, b in compared if a[metric] and b[metric]]

            def orders(data):
                signs = []
                for before, after in data:
                    score = float(before[metric]) - float(after[metric])
                    gain = float(before["new_value"]) - float(after["new_value"])
                    if abs(score) > 1e-12:
                        signs.append(score * gain < 0)
                return len(signs), sum(signs)

            ordered, agreed = orders(available)
            matched_ordered, matched_agreed = orders(shared)
            ranking.append(dict(group, metric=metric, available=len(available), ranked=ordered, agreed=agreed,
                                common_ranked=matched_ordered, common_agreed=matched_agreed))
        observed = [row for pair in pairs for row in pair if row["old_value"] and row["new_value"]]
        predicted = [row for row in observed if row["risk_ratio"] and float(row["risk_ratio"]) < 1.]
        above = lambda row: float(row["new_value"]) > float(row["old_value"]) + 1e-9
        below = lambda row: float(row["new_value"]) < float(row["old_value"]) - 1e-9
        crossing.append(dict(group, observed=len(observed), valid_ratio=sum(bool(row["risk_ratio"]) for row in observed),
                             better=sum(above(row) for row in observed), predicted=len(predicted),
                             predicted_better=sum(above(row) for row in predicted),
                             predicted_lower=sum(below(row) for row in predicted)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "ranking.csv", ranking)
    write_csv(output / "crossings.csv", crossing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, dest="directory", required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
