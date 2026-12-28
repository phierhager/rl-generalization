"""Replay the completed audit with a direct conditional-harm bound."""

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer import triggered_audit_panel as design
from wide_transfer.study import upper_binomial
from wide_transfer.triggered_audit_diagnostics import original_rows
from wide_transfer.triggered_audit_transfer import ALPHA, ARMS, CLOCK, MIN_GAIN, PHASES, RISK


def tighten(rows):
    tail = ALPHA / (5 * len(ARMS) * len(PHASES))
    changed = deepcopy(rows)
    for row in changed:
        seed = f"{design.NAMESPACE}:{row['family']}:{row['draw']}"
        sampled = Random(f"audit-checkpoint:{seed}").randrange(*CLOCK)
        for phase, count in zip(PHASES, (sampled, CLOCK[1]), strict=True):
            if phase not in row["gates"]:
                continue
            gate = row["gates"][phase]
            bound = gate[ARMS[1]]
            exposure_upper = upper_binomial(gate["disagreement"], count, tail)
            direct = min(1., bound["harm_upper"] / exposure_upper)
            approved = bound["lower_gain"] >= MIN_GAIN and max(direct, bound["harm_upper"]) <= RISK
            if bound["approved"] and not approved:
                raise ValueError("the exact conditional probability must preserve previous releases")
            bound.update(conditional_harm_upper=direct, approved=approved)
    return changed


def report(source, output):
    groups = defaultdict(list)
    for row in original_rows(source):
        groups[row["family"], row["regime"]].append(row)
    results = []
    for (family, regime), rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["draw"])
        before = [cell for cell in design.PANEL.aggregate(family, regime, rows) if cell["arm"] == ARMS[1]]
        after = [cell for cell in design.PANEL.aggregate(family, regime, tighten(rows)) if cell["arm"] == ARMS[1]]
        for original, direct in zip(before, after, strict=True):
            if original["phase"] != direct["phase"]:
                raise ValueError("the replay changed an evaluation checkpoint")
            results.append(dict(
                family=family, regime=regime, phase=original["phase"], draws=original["draws"],
                prior_approved=original["approved"], direct_approved=direct["approved"],
                added=direct["approved"] - original["approved"], prior_value=original["value"], direct_value=direct["value"],
                prior_conditional_harm_upper=original["conditional_upper"], direct_conditional_harm_upper=direct["conditional_upper"],
                raw_losses=direct["raw_losses"], risk_pass=direct["risk_pass"], oracle_80=direct["oracle_80"], oracle_90=direct["oracle_90"],
            ))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
