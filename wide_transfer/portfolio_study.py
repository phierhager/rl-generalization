"""Development-only tests of adaptive exploration and retaining productive experience."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import SCHEDULE, audit, episode, learn, select
from wide_transfer.develop import aligned_bank
from wide_transfer.panel import ExternalEpisodes, FAMILIES
from wide_transfer.portfolio import fit_portfolio, portfolio_bank
from wide_transfer.study import oracle, panel_lock, score_policy


DRAWS = range(610000, 610016)
BUDGETS = (4096, 16384)
EXPLORERS = ("reward_guided", "adaptive")
BANKS = ("model", "experience")


def cases(family, seed, budget, explorer):
    root = f"wide-transfer-portfolio:{family}:{seed}:{budget}"
    reference_return = FAMILIES[family].baseline
    env = ExternalEpisodes(family, "stationary", 0, f"fit:{root}")
    try:
        reference = Controller(Representation(), env.interface.fallback)
        measured = episode(env, budget, reference).returned
        method = learn if explorer == "reward_guided" else fit_portfolio
        model, trials = method(env, f"learn:{root}", env.spent + budget // 2, [measured], ())
        if env.blocked:
            raise ValueError("the development learner attempted an illegal action")
    finally:
        env.close()
    discovered = sum(trial.returned > reference_return for trial in trials)
    upper, _ = oracle(family, "stationary")
    for bank in BANKS:
        candidates = aligned_bank(model) if bank == "model" else portfolio_bank(model, trials)
        scorer = ExternalEpisodes(family, "stationary", 0, f"screen-audit:{root}")
        try:
            name, _ = select(scorer, candidates, budget // 4)
            proof = audit(scorer, candidates[name], reference, budget - env.spent, SCHEDULE.reference_trials, 1)
            if scorer.blocked:
                raise ValueError("a proposal attempted an illegal action")
        finally:
            scorer.close()
        results = {tag: score_policy(family, "stationary", root, candidate.record())
                   for tag, candidate in candidates.items()}
        comparator = max(results, key=lambda tag: results[tag]["rank"])
        value = results[name]["validation"]
        yield dict(family=family, draw=seed, budget=budget, explorer=explorer, bank=bank,
                   discovered=discovered, observed_episodes=len(trials), selected=name,
                   selected_value=value, comparator_value=results[comparator]["validation"],
                   gain_fraction=(value - reference_return) / (upper - reference_return),
                   archived="experience" in candidates, certified=proof["bound"] > 0,
                   effective_gain=(value - reference_return) / (upper - reference_return) if proof["bound"] > 0 else 0,
                   audit_guard=proof["alarm"] is not None, audit_trials=len(proof["returns"]))


def study(family, budget, output):
    panel_lock()
    rows = [row for seed, explorer in product(DRAWS, EXPLORERS)
            for row in cases(family, seed, budget, explorer)]
    summary = []
    for explorer, bank in product(EXPLORERS, BANKS):
        selected = [row for row in rows if row["explorer"] == explorer and row["bank"] == bank]
        summary.append(dict(family=family, budget=budget, explorer=explorer, bank=bank, draws=len(selected),
                            discovery=mean(row["discovered"] > 0 for row in selected),
                            successes=mean(row["discovered"] for row in selected),
                            candidate=mean(row["comparator_value"] for row in selected),
                            selected_value=mean(row["selected_value"] for row in selected),
                            certified=sum(row["certified"] for row in selected),
                            certified_gain=mean(row["effective_gain"] for row in selected),
                            archived=sum(row["archived"] for row in selected),
                            selected_archive=sum(row["selected"] == "experience" for row in selected),
                            audit_guard=sum(row["audit_guard"] for row in selected)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "development.csv", summary)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--budget", type=int, choices=BUDGETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.budget, args.output)
