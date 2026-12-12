"""Test action deletions in observed productive subplans."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.report import mean_interval, risk_interval
from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from online_motif.study import FAMILIES, HORIZONS, REGIMES, Motif, RepeatedShift, archive, audit, exact_value
from online_study.__main__ import ROOT, compressed_records, dependencies, read_records, verify_files
from online_study.experiment import PROBE_REFRESH, Interaction, UNINFORMATIVE, identifier
from online_study.learning import ALPHA, Controller, PlanningModel
from online_study.report import known_value
from online_study.worlds import ProtectedEpisodes, REFERENCE_RETURN, make_world


METHODS = ("continued", "deletions")
SEEDS = range(81000, 81256)
SMOKE_SEEDS = range(91000, 91001)


def shorter_actions(actions):
    """Try large contiguous deletions first and keep both endpoints."""
    for width in range(len(actions) - 2, 0, -1):
        for start in range(1, len(actions) - width):
            yield actions[:start] + actions[start + width:]


def edit_options(motif, attempted):
    if motif is None:
        return {}
    choices = {}
    for cue, script in motif.recipes:
        actions = tuple(action for action, _ in script)
        for shortened in shorter_actions(actions):
            key = (motif.anchor, cue, shortened)
            if key not in attempted:
                choices[cue] = key
                break
    return choices


def try_edit(learner, motif, choices, attempted, budget):
    environment = learner.environment
    limit = min(budget, environment.spent + environment.interface.horizon + 1)
    start = environment.reset()
    first, response = environment.step(motif.first)
    observed = [(first, response)]
    chosen = choices.get(response.observation) if start == motif.anchor else None
    complete = False
    if chosen is not None and not response.done and len(chosen[-1]) - 1 <= limit - environment.spent:
        attempted.add(chosen)
        complete = True
        for action in chosen[-1][1:]:
            actual, result = environment.step(action)
            observed.append((actual, result))
            if result.done or result.reward > 0:
                break
    environment.truncate()
    horizon = environment.interface.horizon
    learner.learner.learn(start, [(horizon - t, action, result) for t, (action, result) in enumerate(observed)])
    learner.trace(dict(role="edit", observation=start,
                       steps=[(action, action, result, None) for action, result in observed]))
    last = observed[-1][1]
    return complete, complete and last.reward > 0 and last.observation == start


def probe_episode(learner, budget):
    spent = learner.environment.spent
    if learner.probe_policy is None or spent - learner.plan_epoch >= PROBE_REFRESH:
        fitted = PlanningModel(learner.learner.ranked()[0], learner.learner)
        learner.probe_policy = fitted.plan(probe="directed")
        learner.plan_epoch = spent
    learner.episode(budget, "probe", learner.probe_policy)


def collect(world, family, horizon, seed, method, smoke):
    shared, end, audit_cap = (128, 256, 320) if smoke else (1024, 2048, 2048)
    root = f"interventions:{family}:{horizon}:{seed}"
    environment = ProtectedEpisodes(world, f"probe:{root}")
    episodes = []
    learner = Interaction(environment, root, UNINFORMATIVE, "directed", episodes.append)
    learner.episode(2, "reference", learner.reference)
    learner.probe(shared)
    prefix_hash = identifier(episodes)
    attempted = set()
    edits, productive = 0, 0
    if method == "continued":
        learner.probe(end)
    else:
        while environment.spent < end:
            motif, _ = archive(episodes, environment.interface, learner.learner.reference)
            choices = edit_options(motif, attempted)
            if not choices or environment.spent + 2 > end:
                probe_episode(learner, end)
                continue
            tried, worked = try_edit(learner, motif, choices, attempted, end)
            edits += tried
            productive += worked
    nominal, forecast = learner.propose()
    motif, estimate = archive(episodes, environment.interface, learner.learner.reference)
    proposals = {"original": nominal.record()}
    forecasts = {"original": forecast["gain"] + learner.learner.reference}
    if motif is not None:
        proposals["motif"] = motif.record()
        forecasts["motif"] = estimate
    chosen = max(forecasts, key=forecasts.get)
    candidate = nominal if chosen == "original" else motif
    shifted = RepeatedShift(world)
    results = {regime: audit(candidate, active, f"audit:{root}", audit_cap)
               for regime, active in zip(REGIMES, (world, shifted), strict=True)}
    return dict(prefix_hash=prefix_hash, proposals=proposals,
                proposal_hashes={key: identifier(value) for key, value in proposals.items()},
                chosen=chosen, audits=results, probes=environment.spent, edits=edits, productive=productive,
                violations=environment.violations)


def freeze_case(family, horizon, seed, smoke):
    world = make_world(family, horizon, seed)
    arms = {method: collect(world, family, horizon, seed, method, smoke) for method in METHODS}
    if len({arm["prefix_hash"] for arm in arms.values()}) != 1:
        raise ValueError("methods received different protected prefixes")
    return dict(family=family, horizon=horizon, seed=seed, arms=arms)


def score(case):
    labels = {key: case[key] for key in ("family", "horizon", "seed")}
    base = make_world(labels["family"], labels["horizon"], labels["seed"])
    oracle_gain = known_value(base) - REFERENCE_RETURN
    if oracle_gain <= 0:
        raise ValueError("registered task has no oracle gain")
    rows = []
    for method, arm in case["arms"].items():
        policies = {}
        for key, data in arm["proposals"].items():
            if identifier(data) != arm["proposal_hashes"][key]:
                raise ValueError("frozen candidate hash mismatch")
            policies[key] = Controller.restore(data, base.horizon) if key == "original" else Motif.restore(data)
        for regime, world in zip(REGIMES, (base, RepeatedShift(base)), strict=True):
            gains = {key: exact_value(policy, world) - REFERENCE_RETURN for key, policy in policies.items()}
            selected = gains[arm["chosen"]]
            trial = arm["audits"][regime]
            approved = trial["bound"] > 0
            rows.append(dict(**labels, method=method, regime=regime, chosen=arm["chosen"],
                             best=max(0.0, *gains.values()) / oracle_gain, selected=selected / oracle_gain,
                             certified=selected / oracle_gain if approved else 0.0, approved=approved,
                             harm=approved and selected < -1e-12, probes=arm["probes"], edits=arm["edits"],
                             productive=arm["productive"], audit_pairs=len(trial["pairs"]), audit_spent=trial["spent"],
                             violations=arm["violations"] + trial["violations"]))
    return rows


def summarize(rows, smoke):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["horizon"], row["regime"], row["method"]].append(row)
    aggregates = []
    for (family, horizon, regime, method), group in sorted(groups.items()):
        deployed = sum(row["approved"] in (True, "True") for row in group)
        harmed = sum(row["harm"] in (True, "True") for row in group)
        aggregates.append(dict(family=family, horizon=horizon, regime=regime, method=method,
                               draws=len(group), deployed=deployed, harmed=harmed,
                               conditional_upper=risk_interval(harmed, deployed, ALPHA / len(groups))[1],
                               **{field: mean(float(row[field]) for row in group)
                                  for field in ("best", "selected", "certified", "edits", "productive", "audit_pairs")}))
    comparisons = []
    count = len(FAMILIES) * len(HORIZONS)
    for family, horizon in sorted({(key[0], key[1]) for key in groups}):
        control = {row["seed"]: row for row in groups[family, horizon, "stationary", "continued"]}
        edits = groups[family, horizon, "stationary", "deletions"]
        differences = [float(row["best"]) - float(control[row["seed"]]["best"]) for row in edits]
        lower = mean_interval(differences, -4 / 3, 4 / 3, ALPHA / count)[0]
        comparisons.append(dict(family=family, horizon=horizon, draws=len(edits), lift=mean(differences), lower=lower))
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   candidate_gate=None if smoke else all(row["lower"] >= 0.05 for row in comparisons),
                   violations=sum(int(row["violations"]) for row in rows))
    return aggregates, comparisons, summary


def sources():
    paths = [ROOT / name for name in ("online_interventions.py", "ONLINE_INTERVENTION_PROTOCOL.md",
                                     ".github/workflows/interventions.yml", "confirmatory/report.py",
                                     "confirmatory/requirements-core.txt")]
    paths.extend(sorted((ROOT / "online_study").glob("*.py")))
    paths.extend(sorted((ROOT / "online_motif").glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


def run_shard(output, family, horizon, index, shards, smoke=False):
    seeds = SMOKE_SEEDS if smoke else SEEDS
    if not 0 <= index < shards <= len(seeds):
        raise ValueError("shard falls outside the registered seed partition")
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "frozen.jsonl.gz"
    with compressed_records(frozen) as write:
        for seed in seeds[index::shards]:
            write(freeze_case(family, horizon, seed, smoke))
    manifest = output / "freeze.json"
    settings = dict(family=family, horizon=horizon, shard=index, shards=shards, smoke=smoke,
                    sources=sources(), dependencies=dependencies(), hashes={frozen.name: file_hash(frozen)})
    write_json(manifest, settings)
    seal = file_hash(manifest)
    verify_files(output, settings["hashes"])
    rows = [row for case in read_records(frozen) for row in score(case)]
    observations = output / "observations.csv"
    write_csv(observations, rows)
    write_json(output / "score.json", dict(freeze_sha=seal, hashes={observations.name: file_hash(observations)}))


def report(output, inputs):
    catalog, rows, configuration = set(), [], None
    for path in sorted(inputs.rglob("score.json")):
        shard = path.parent
        record = read_json(path)
        manifest = shard / "freeze.json"
        if file_hash(manifest) != record["freeze_sha"]:
            raise ValueError("scored shard has a different freeze manifest")
        settings = read_json(manifest)
        signature = tuple(settings[field] for field in ("shards", "smoke", "sources", "dependencies"))
        if configuration is None:
            configuration = signature
        if configuration != signature:
            raise ValueError("shards combine incompatible study configurations")
        key = tuple(settings[field] for field in ("family", "horizon", "shard"))
        if key in catalog:
            raise ValueError(f"duplicate shard {key}")
        catalog.add(key)
        verify_files(shard, record["hashes"])
        rows.extend(read_csv(shard / "observations.csv"))
    if configuration is None:
        raise ValueError("provide at least one scored shard")
    shards, smoke, _, _ = configuration
    expected = {(family, horizon, index) for family in FAMILIES for horizon in HORIZONS for index in range(shards)}
    if catalog != expected:
        raise ValueError(f"incomplete or unexpected shards: {sorted(catalog ^ expected)}")
    aggregates, comparisons, summary = summarize(rows, smoke)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "observations.csv", rows)
    write_csv(output / "curves.csv", aggregates)
    write_csv(output / "comparisons.csv", comparisons)
    write_json(output / "summary.json", summary)
    lines = ["# Productive action interventions", "", f"Profile **{summary['profile']}**. Scored {summary['arms']:,} arms.",
             "", "| Family | Horizon | Mean candidate lift | Simultaneous lower bound |",
             "| --- | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['lift']:+.3f} | {r['lower']:+.3f} |" for r in comparisons)
    if summary["candidate_gate"] is not None:
        lines.extend(["", f"The candidate gate {'passed' if summary['candidate_gate'] else 'fell short'}."])
    lines.extend(["", "| Family | Horizon | Regime | Method | Certified gain | Approved | Harmed | Conditional upper |",
                  "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |"])
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['certified']:.1%} | "
                 f"{r['deployed']} | {r['harmed']} | {r['conditional_upper']:.1%} |" for r in aggregates)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "shard", "report"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--horizon", type=int, choices=HORIZONS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "smoke":
        for family in FAMILIES:
            for horizon in HORIZONS:
                shard = args.output_dir / "shards" / f"{family}-{horizon}"
                run_shard(shard, family, horizon, 0, 1, smoke=True)
        report(args.output_dir / "report", args.output_dir / "shards")
    elif args.stage == "shard":
        if args.family is None or args.horizon is None:
            parser.error("shard requires a family and horizon")
        run_shard(args.output_dir, args.family, args.horizon, args.shard, args.shards)
    else:
        if args.input_dir is None:
            parser.error("report requires an input directory")
        report(args.output_dir, args.input_dir)


if __name__ == "__main__":
    main()
