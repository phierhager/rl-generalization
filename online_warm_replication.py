"""Independently replicate the frozen direct repair rule at the original deadline."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_study.__main__ import ROOT
from online_study.learning import ALPHA
from online_warm_repair import FAMILIES, HORIZONS, freeze_case
from online_warm_repair_study import score as score_original
from online_warm_repair_study import sources as original_sources
from registered_online import Study


SEEDS = range(381000, 383048)
SMOKE_SEEDS = range(391000, 391001)
REGIMES = ("drift", "new_reward")


def score(case):
    return [row for row in score_original(case) if row["method"] == "repair"]


def summarize(rows, smoke):
    cells = defaultdict(list)
    for row in rows:
        cells[row["family"], int(row["horizon"]), row["regime"]].append(row)
    expected_cells = len(FAMILIES) * len(HORIZONS) * len(REGIMES)
    if not smoke and (len(cells) != expected_cells
                      or any({int(row["seed"]) for row in group} != set(SEEDS) or len(group) != len(SEEDS) for group in cells.values())):
        raise ValueError("the report does not include every registered draw")
    curves = []
    for (family, horizon, regime), group in sorted(cells.items()):
        n = len(group)
        prior = sum(yes(r["pre_approval"]) for r in group)
        prior_harm = sum(yes(r["pre_harm"]) for r in group)
        approved = sum(yes(r["approved"]) for r in group)
        harm = sum(yes(r["harm"]) for r in group)
        values = [float(r["certified"]) for r in group]
        delay = [int(r["confirmation_delay"]) for r in group if yes(r["approved"])]
        delays = [int(r["fallback_delay"]) for r in group]
        tail = ALPHA / (4 * expected_cells)
        curves.append(dict(family=family, horizon=horizon, regime=regime, draws=n,
                           old_harm=sum(yes(r["stale_harm"]) for r in group), approved=approved, harmed=harm,
                           mean_gain=mean(values), lower=mean_interval(values, -1 / 3, 1, ALPHA / expected_cells)[0],
                           pre_approved=prior, pre_harmed=prior_harm,
                           pre_harm_upper=risk_interval(prior_harm, n, tail)[1],
                           pre_conditional_upper=risk_interval(prior_harm, prior, tail)[1],
                           post_harm_upper=risk_interval(harm, n, tail)[1],
                           post_conditional_upper=risk_interval(harm, approved, tail)[1],
                           fallback_delay=max(delays), minimum_fallback_delay=min(delays),
                           mean_confirmation_delay=mean(delay) if delay else None))
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   recovery_gate=None if smoke else all(r["lower"] >= 0.80 for r in curves),
                   fallback_gate=None if smoke else all(0 <= r["minimum_fallback_delay"] <= r["fallback_delay"] <= 256 for r in curves),
                   harm_gate=None if smoke else all(max(r[key] for key in ("pre_harm_upper", "pre_conditional_upper",
                                                                        "post_harm_upper", "post_conditional_upper")) <= 0.05 for r in curves),
                   violations=sum(int(r["violations"]) for r in rows))
    lines = ["# Independent interaction-time recovery replication", "", f"Profile **{summary['profile']}**. Scored {len(rows):,} draws.",
             "", "| Family | Horizon | Regime | Certified gain | Lower bound | Prior approvals | New approvals | Harmed |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['mean_gain']:.1%} | {r['lower']:.1%} | "
                 f"{r['pre_approved']} | {r['approved']} | {r['harmed']} |" for r in curves)
    if not smoke:
        for gate, label in (("fallback_gate", "The certificate expiry gate"), ("recovery_gate", "The recovery gate"),
                            ("harm_gate", "The 5% harm gate")):
            lines.extend(["", f"{label} {'passed' if summary[gate] else 'fell short'}."])
    return {"curves.csv": curves}, summary, "\n".join(lines) + "\n"


def sources():
    result = original_sources()
    for name in ("online_warm_replication.py", "ONLINE_WARM_REPLICATION_PROTOCOL.md", ".github/workflows/warm-replication.yml"):
        result[name] = file_hash(ROOT / name)
    return result


STUDY = Study("Independent interaction-time recovery replication", FAMILIES, HORIZONS, REGIMES,
              SEEDS, SMOKE_SEEDS, sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()
