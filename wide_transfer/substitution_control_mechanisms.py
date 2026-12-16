"""Attribute closed-loop substitutions and stress the payout floor."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.substitution_control import DRAWS, originals, panel


def report(source, output):
    cases = originals(source)
    tail = .05 / (5 * len(cases))
    rows = []
    for (family, law, schedule), outcomes in cases.items():
        floor = panel.FAMILIES[family].baseline
        horizon = panel.FAMILIES[family].horizon - 1
        count = {"reference": 0, "one": 1, "two": 2, "student": horizon,
                 "fixed_eighth": horizon // 8, "independent_eighth": horizon // 8,
                 "fixed_quarter": horizon // 4, "independent_quarter": horizon // 4,
                 "fixed_half": horizon // 2, "independent_half": horizon // 2}[schedule]
        ref = cases[family, law, "reference"]
        one = cases[family, law, "one"]
        paired = [outcomes[draw] for draw in DRAWS]
        approved = [row["approved"] == "True" for row in paired]
        raw = [float(row["payout"]) for row in paired]
        repriced = [float(row["shadow"]) if live else floor for row, live in zip(paired, approved, strict=True)]
        conditional = [float(row["shadow_harm"]) for row, live in zip(paired, approved, strict=True) if live]
        unconditional = [float(row["shadow_harm"]) if live else 0.
                         for row, live in zip(paired, approved, strict=True)]
        has_release = bool(conditional)
        risk = 1 - lower_mean([1 - value for value in conditional], tail) if has_release else None
        harm_lower = lower_mean(conditional, tail) if has_release else None
        linear = [float(ref[draw]["payout"]) + count * (float(one[draw]["payout"]) - float(ref[draw]["payout"]))
                  for draw in DRAWS]
        lower = lower_mean(repriced, tail)
        width = 1 - floor
        relative = [float(row["released"]) - float(ref[draw]["payout"])
                    for draw, row in zip(DRAWS, paired, strict=True)]
        relative_lower = width * (2 * lower_mean([(.5 + delta / (2 * width)) for delta in relative], tail) - 1)
        rows.append(dict(family=family, regime=law, schedule=schedule, slots=count,
                         raw_value=mean(raw), linear_value=mean(linear), relative_value=mean(relative),
                         relative_value_lower=relative_lower,
                         nonlinear_residual=mean(a-b for a,b in zip(raw,linear,strict=True)),
                         changed=mean(int(row["changed"]) for row in paired),
                         shadow_live=sum(approved), shadow_value=mean(repriced), shadow_value_lower=lower,
                         ceiling_80=lower >= floor + .8 * (1 - floor),
                         unconditional_harm=mean(unconditional),
                         unconditional_harm_upper=1-lower_mean([1-value for value in unconditional],tail),
                         conditional_harm=mean(conditional) if has_release else None,
                         conditional_harm_upper=risk, conditional_harm_lower=harm_lower,
                         harm_pass=risk is not None and risk <= .05,
                         evidence_of_excess=harm_lower is not None and harm_lower > .05))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))
