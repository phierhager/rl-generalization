"""Measure whether compositional proposals can reach the original stationary target."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_composition import RefiningArchive, compose, expand
from online_event import exact_evaluation
from online_repair import screen
from online_replay import PrefixArchive, candidate_bank, restore
from online_split_audit import confirm
from online_study.__main__ import ROOT
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import ALPHA
from online_study.report import known_value
from online_study.worlds import FAMILIES, HORIZONS, REFERENCE_RETURN, ProtectedEpisodes, make_world
from registered_online import Study


SEEDS = range(281000, 282024)
SMOKE_SEEDS = range(291000, 291001)
REGIMES = ("stationary",)
METHODS = ("observed", "composed", "refined")
PROFILES = {False: (2048, 768, 2048), True: (256, 288, 512)}


def collect(world, root, budget, archive):
    environment = ProtectedEpisodes(world, f"probe:{root}")
    episodes = []
    learner = Interaction(environment, root, UNINFORMATIVE, "directed", episodes.append)
    learner.episode(2, "reference", learner.reference)
    library = archive(learner.active_actions, learner.rng)
    while environment.spent < budget:
        library.explore(learner, budget, replay=False)
    policies, bank = candidate_bank(learner, episodes, environment.interface)
    candidates = compose(episodes, environment.interface, learner.learner.reference)
    return policies, bank, candidates, environment.spent, environment.violations, identifier(episodes)


def freeze_case(family, horizon, seed, regime, smoke):
    world = make_world(family, horizon, seed, regime)
    root = f"composition:{family}:{horizon}:{seed}"
    fit_budget, screen_budget, budget = PROFILES[smoke]
    observed = collect(world, root, fit_budget, PrefixArchive)
    refined = collect(world, root, fit_budget, RefiningArchive)
    arms = {}
    for method, fitted in zip(METHODS, (observed, observed, refined), strict=True):
        policies, bank, candidates, steps, violations, fit_sha = fitted
        if method != "observed":
            policies, bank = expand(policies, bank, candidates)
        ordering = list(policies)
        sampled = screen(policies, world, f"screen:{root}", screen_budget)
        allowance = budget - sampled["spent"]
        audit = confirm(policies[sampled["selected"]], world, f"confirmation:{root}", allowance, split=True)
        arms[method] = dict(bank=bank, ordering=ordering, bank_sha=identifier(dict(bank=bank, ordering=ordering)),
                            fit_steps=steps, fit_sha=fit_sha, fit_violations=violations, screen=sampled,
                            audit=audit, allowance=allowance)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, smoke=smoke, arms=arms)


def score(case):
    keys = ("family", "horizon", "seed", "regime")
    labels = {key: case[key] for key in keys}
    world = make_world(*(labels[key] for key in keys))
    oracle_gain = known_value(world) - REFERENCE_RETURN
    if oracle_gain < 0.75 - 1e-10:
        raise ValueError("registered oracle value falls below the normalization bound")
    original, composed = (case["arms"][method] for method in METHODS[:2])
    if composed["fit_sha"] != original["fit_sha"] or any(composed["bank"].get(name) != data for name, data in original["bank"].items()):
        raise ValueError("composition differs from the original fitting evidence")
    fit_budget, screen_budget, budget = PROFILES[case["smoke"]]
    rows = []
    for method in METHODS:
        arm = case["arms"][method]
        bank, ordering = arm["bank"], arm["ordering"]
        if identifier(dict(bank=bank, ordering=ordering)) != arm["bank_sha"] or set(bank) != set(ordering):
            raise ValueError("frozen bank or ranking differs from its manifest")
        screening, audit = arm["screen"], arm["audit"]
        name = screening["selected"]
        if name not in bank or set(screening["pairs"]) != set(bank):
            raise ValueError("selection differs from the frozen bank")
        spent = audit["candidate_steps"] + audit["reference_steps"]
        if (arm["fit_steps"] != fit_budget or screening["spent"] > screen_budget
                or arm["allowance"] != budget - screening["spent"] or spent > arm["allowance"]):
            raise ValueError("selection or confirmation exceeds its assigned interaction budget")
        values = {}
        for name_in_bank in ordering:
            plan = restore(name_in_bank, bank[name_in_bank], world.interface.horizon)
            value, actions = exact_evaluation(plan, world)
            if not actions.issubset(world.interface.protected):
                raise ValueError("frozen controller uses a deployment-only action")
            values[name_in_bank] = (value - REFERENCE_RETURN) / oracle_gain
        gain = values[name]
        approved = audit["bound"] > 0
        certified = gain if approved else 0.0
        rows.append(dict(**labels, method=method, selected=name, approved=approved, harm=approved and gain < -1e-12,
                         near_oracle=certified >= 0.9 - 1e-12, best=max(0.0, *values.values()), selected_gain=gain,
                         certified=certified, new_candidates=sum(name.startswith("composed-") for name in bank),
                         fit_steps=arm["fit_steps"], screen_steps=screening["spent"], audit_steps=spent,
                         candidate_trials=len(audit["candidate_returns"]), reference_trials=len(audit["reference_returns"]),
                         violations=arm["fit_violations"] + screening["violations"] + audit["violations"]))
    return rows


def summarize(rows, smoke):
    cells = defaultdict(list)
    for row in rows:
        cells[row["family"], int(row["horizon"]), row["method"]].append(row)
    if not smoke and (len(cells) != len(FAMILIES) * len(HORIZONS) * len(METHODS)
                      or any(len(group) != len(SEEDS) for group in cells.values())):
        raise ValueError("the report does not include every registered draw")
    curves = []
    contrasts = []
    for (family, horizon, method), group in sorted(cells.items()):
        n = len(group)
        approved = sum(yes(row["approved"]) for row in group)
        harm = sum(yes(row["harm"]) for row in group)
        scores = [float(row["certified"]) for row in group]
        tail = ALPHA / (2 * len(cells))
        curves.append(dict(family=family, horizon=horizon, method=method, draws=n, approved=approved, harmed=harm,
                           selected_composition=sum(row["selected"].startswith("composed-") for row in group),
                           near_oracle=sum(yes(row["near_oracle"]) for row in group),
                           gain_lower=mean_interval(scores, -1 / 3, 1, ALPHA / (len(FAMILIES) * len(HORIZONS)))[0],
                           harm_upper=risk_interval(harm, n, tail)[1],
                           conditional_harm_upper=risk_interval(harm, approved, tail)[1],
                           **{name: mean(float(row[name]) for row in group) for name in (
                               "best", "selected_gain", "certified", "screen_steps", "audit_steps", "candidate_trials")}))
        if method != "observed":
            paired = {row["seed"]: row for row in cells[family, horizon, "observed"]}
            lift = [gain - float(paired[row["seed"]]["certified"]) for gain, row in zip(scores, group, strict=True)]
            contrasts.append(dict(family=family, horizon=horizon, method=method, lift=mean(lift),
                                  lower=mean_interval(lift, -4 / 3, 4 / 3, ALPHA / (2 * len(FAMILIES) * len(HORIZONS)))[0]))
    refined = [row for row in curves if row["method"] == "refined"]
    composed = [row for row in contrasts if row["method"] == "composed" and row["family"] == "delayed"]
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   near_oracle_gate=None if smoke else all(row["gain_lower"] >= 0.9 for row in refined),
                   composition_gate=None if smoke else all(row["lower"] >= 0.05 for row in composed),
                   harm_gate=None if smoke else all(max(row["harm_upper"], row["conditional_harm_upper"]) <= 0.05
                                                    for row in refined),
                   violations=sum(int(row["violations"]) for row in rows))
    lines = ["# Learning by composing observed transitions", "", f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.",
             "", "| Family | Horizon | Method | Proposal ceiling | Certified gain | Lower bound | Approved | Harmed |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['method']} | {r['best']:.1%} | {r['certified']:.1%} | "
                 f"{r['gain_lower']:.1%} | {r['approved']} | {r['harmed']} |" for r in curves)
    if not smoke:
        for gate, label in (("near_oracle_gate", "The stationary near-oracle gate"),
                            ("composition_gate", "The actuator composition gate"), ("harm_gate", "The 5% harm gate")):
            lines.extend(["", f"{label} {'passed' if summary[gate] else 'fell short'}."])
    return {"curves.csv": curves, "comparisons.csv": contrasts}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_composition.py", "online_composition_study.py", "online_split_audit.py", "online_goal_repair.py",
        "online_repair.py", "registered_online.py", "online_replay.py", "online_screening.py", "online_event.py",
        "online_interventions.py", "ONLINE_COMPOSITION_PROTOCOL.md", ".github/workflows/composition.yml",
        "confirmatory/report.py", "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif", "online_composition_tests"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Composed productive routes", FAMILIES, HORIZONS, REGIMES, SEEDS, SMOKE_SEEDS,
              sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()
