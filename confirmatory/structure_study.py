"""Freeze and verify identified planners on fresh controlled logs."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from frontier import ALPHA, MIN_GAIN, gain
from . import evaluation
from .benchmarks import continuous_parameters, controlled, reset_grid
from .candidates import CandidateSet, Case
from .identified import (ACTIONS, branch_parameter_set, branching_routes, continuous_parameters_from_log,
                         grid_coordinates, native_bounds, native_candidates, native_step, policy_table)
from .learner import BUDGETS, Encoding, fit_offline
from .report import MASS_WIN, curve_table, frontier_table, mean_interval, qualify
from .study import (checked_observations, file_hash, package_versions, read_json, verified_file,
                    write_csv, write_json)


FAMILIES = ("branching", "continuous")
HORIZON = 32
DRAW_START = 181000
DRAWS = 1024
STRESS_DRAWS = 16


def rollout(plan, table, encoding, behavior, parameters, horizon):
    state = reset_grid()
    alive = np.ones(len(state), dtype=bool)
    reward_total = exposure = 0.0
    for time in range(horizon):
        reference = behavior[encoding.states(state)]
        action = table[time][grid_coordinates(state)] if table is not None and time < plan["prefix"] else reference
        controls = ACTIONS[action]
        exposure += np.sum(alive & (np.abs(controls) > 0.5) & (action != reference))
        state, reward, failure = native_step(state, controls, parameters)
        reward_total += np.sum(alive * reward)
        alive &= ~failure
    scale = len(alive) * horizon
    return reward_total / scale, exposure / scale


def structure_rows(case, dataset, fit, candidates):
    native = case.family == "continuous"
    parameters = continuous_parameters_from_log(dataset.log) if native else branch_parameter_set(dataset.log)
    lower_p, upper_p = parameters if not native and parameters is not None else (None, None)
    reference_upper = native_bounds(parameters, fit.encoding, fit.behavior, HORIZON)[1] if native and parameters else 1.0
    reference = rollout({}, None, fit.encoding, fit.behavior, parameters.values, HORIZON)[0] if native and parameters else 0.0
    rows = []
    for budget in BUDGETS:
        prefix = int(np.floor(budget * HORIZON + 1e-12))
        if native:
            policies = native_candidates(parameters, fit, HORIZON, prefix, reference_upper)
            gain_policy = next((p for p in policies if p["bonus"] == 0.0), None)
            frontier_policy = max(policies, key=lambda p: (p["lower_mass"], p["lower_gain"]), default=None)
        else:
            policies = branching_routes(lower_p, HORIZON, prefix)
            gain_policy = max(policies, key=lambda p: (p.lower_gain, p.lower_mass), default=None)
            frontier_policy = max(policies, key=lambda p: (p.lower_mass, p.lower_gain), default=None)
        for method, plan in (("identified_gain", gain_policy), ("identified_frontier", frontier_policy)):
            row = dict(method=method, budget=budget, slot=0, deployed=plan is not None,
                       point_gain=0.0, lower_gain=0.0, lower_mass=0.0)
            if native and plan is not None:
                table = policy_table(plan, HORIZON)
                predicted, _ = rollout(plan, table, fit.encoding, fit.behavior, parameters.values, HORIZON)
                row.update(native_plan=plan, point_gain=gain(predicted, reference), lower_gain=plan["lower_gain"],
                           lower_mass=plan["lower_mass"])
            if not native and plan is not None:
                table = candidates.baseline.copy()
                for time, action in enumerate(plan.actions):
                    table[time, :-1] = action
                row["slot"] = len(candidates.tables)
                candidates.tables.append(table)
                counts = np.bincount(plan.actions, minlength=3)[1:]
                point_gain = np.prod(((lower_p + upper_p) / 2) ** counts) - 0.4
                row.update(point_gain=float(point_gain), lower_gain=plan.lower_gain, lower_mass=plan.lower_mass)
            rows.append(row)
    return rows


def freeze(root, family, shard, shards, smoke):
    directory = root / "frozen"
    manifest_path = root / "freeze.json"
    if manifest_path.exists():
        raise ValueError(f"Output has a frozen run already: {root}")
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    cases = []
    families = (family,) if family is not None else FAMILIES
    for benchmark in families:
        for index in range(shard, 4 if smoke else DRAWS, shards):
            seed = (15100 if smoke else DRAW_START) + index
            case = Case(benchmark, "heldout", seed, HORIZON, experiment="identified")
            dataset = controlled(benchmark, seed, 0.0, 0.5, 256 if smoke else 4096)
            fit = fit_offline(benchmark, dataset, seed)
            candidates = CandidateSet(case, fit, include_spaced=False)
            candidates.primary()
            original = [row for row in candidates.rows if row["method"] != "audit"]
            identified = structure_rows(case, dataset, fit, candidates)
            metadata = dict(family=benchmark, seed=seed, horizon=HORIZON, case_id=case.key,
                            dataset_id=dataset.identity, split="heldout", condition="primary",
                            stress=index < STRESS_DRAWS)
            rows = [dict(metadata, **row) for row in original + identified]
            name = case.key
            weights = directory / f"{name}.npz"
            np.savez_compressed(weights, tables=np.stack(candidates.tables), nominal=fit.nominal.transitions,
                                **vars(fit.encoding))
            candidates_path = directory / f"{name}.json"
            write_json(candidates_path, rows)
            cases.append(name)
            for path in (weights, candidates_path):
                files[path.name] = file_hash(path)
    if not cases:
        raise ValueError("No cases for this shard")
    write_json(manifest_path, dict(profile="structure-smoke" if smoke else "structure", cases=cases, files=files,
                                   split="heldout", commit=os.environ.get("GITHUB_SHA", "local"),
                                   packages=package_versions(), shard=shard, shards=shards))
    print(f"Froze {len(cases)} structural cases in {manifest_path}", flush=True)
    return file_hash(manifest_path)


def evaluate_draw(directory, name, hashes):
    with np.load(verified_file(directory, name + ".npz", hashes), allow_pickle=False) as arrays:
        encoding = Encoding(*(arrays[key] for key in ("centers", "location", "scale", "actions", "rare")))
        tables = arrays["tables"]
        nominal = arrays["nominal"]
    rows = read_json(verified_file(directory, name + ".json", hashes))
    first = rows[0]
    result = []
    for world in (("within", "outside") if first["stress"] else ("within",)):
        seed, family = first["seed"], first["family"]
        if family == "branching":
            returns, mass, _, _ = evaluation.tabular(tables, seed, world, 0.0, nominal)
            truth = None
        else:
            returns, mass, _, _ = evaluation.continuous(tables, encoding, seed, world, 0.0, nominal)
            truth = (*continuous_parameters(seed, world), 0.5, 0.05)
        native_results = {}
        for row in rows:
            if "native_plan" in row:
                plan = row["native_plan"]
                key = plan["table_sha256"], plan["prefix"]
                if key not in native_results:
                    native_results[key] = rollout(plan, policy_table(plan, HORIZON), encoding,
                                                  tables[0, 0], truth, HORIZON)
                value, exposure = native_results[key]
            else:
                value, exposure = returns[row["slot"]], mass[row["slot"]]
            raw_gain = gain(float(value), float(returns[0]))
            active = row["deployed"]
            result.append(dict(row | {"condition": "primary" if world == "within" else "dynamics_shift"},
                               raw_gain=raw_gain, raw_mass=float(exposure), gain=raw_gain if active else 0.0,
                               mass=float(exposure) if active else 0.0, harmful=bool(active and raw_gain < 0)))
    return result


def evaluate(root, frozen_sha):
    path = root / "freeze.json"
    if file_hash(path) != frozen_sha:
        raise ValueError("Frozen case list differs from the approved digest")
    spec = read_json(path)
    if spec["commit"] != os.environ.get("GITHUB_SHA", "local"):
        raise ValueError("Frozen study commit differs from the evaluator commit")
    rows = []
    for name in spec["cases"]:
        rows.extend(evaluate_draw(root / "frozen", name, spec["files"]))
    if file_hash(path) != frozen_sha:
        raise ValueError("Frozen case list changed during evaluation")
    table = root / "observations.csv"
    write_csv(table, rows)
    write_json(root / "manifest.json", dict(profile=spec["profile"], split="heldout", commit=spec["commit"],
               cases=len(spec["cases"]), frozen_sha256=frozen_sha, outputs={table.name: file_hash(table)}))
    print(f"Evaluated {len(rows)} frozen candidates in {root}", flush=True)


def displacement_ceiling(family, budget):
    if family == "branching":
        # Under the registered target worlds each unsupported move survives with probability at most .94.
        return sum(0.94 ** index for index in range(int(np.floor(budget * HORIZON + 1e-12)))) / HORIZON
    return budget


def efficiency_bounds(rows, curves):
    tape = defaultdict(dict)
    for row in rows:
        if row["condition"] == "primary":
            key = row["family"], row["method"], float(row["budget"])
            tape[key][row["seed"]] = float(row["mass"])
    tests = []
    for family in FAMILIES:
        new = [row for row in curves if row["family"] == family and row["method"] == "identified_frontier"
               and row["deployed"] and qualify(row["risk_high"], row["gain_low"])]
        possible = [row for row in curves if row["family"] == family and row["method"] != "identified_frontier"
                    and row["budget"] > 0 and qualify(row["risk_low"], row["gain_high"])]
        reference = next(row for row in curves if row["family"] == family and row["method"] == "behavior_cloning"
                         and row["budget"] == 0)
        for arm in new:
            for competitor in [reference, *possible]:
                tests.append((family, arm, competitor))
    nominal_tests = len(FAMILIES) * (len(BUDGETS) - 1) * (1 + 6 * (len(BUDGETS) - 1))
    tail = ALPHA / (4 * nominal_tests)
    comparisons = []
    minimum = defaultdict(list)
    for family, arm, competitor in tests:
        selected = tape[family, "identified_frontier", arm["budget"]]
        other = tape[family, competitor["method"], competitor["budget"]]
        if selected.keys() != other.keys():
            raise ValueError("Paired comparisons require the same independent draws")
        differences = np.array([selected[seed] - other[seed] for seed in sorted(selected)])
        lower, upper = mean_interval(differences, -displacement_ceiling(family, competitor["budget"]),
                                     displacement_ceiling(family, arm["budget"]), tail)
        minimum[family, arm["budget"]].append(lower)
        comparisons.append(dict(family=family, budget=arm["budget"], comparator=competitor["method"],
                                comparator_budget=competitor["budget"], mean_extension=float(differences.mean()),
                                lower_extension=lower, upper_extension=upper))
    extension = {family: max((min(bounds) for (name, _), bounds in minimum.items() if name == family), default=None)
                 for family in FAMILIES}
    return comparisons, extension


def report(output, inputs):
    rows, profiles, commits, manifests = [], set(), set(), []
    for path in sorted(inputs):
        manifest, data = checked_observations(path, "heldout")
        profiles.add(manifest["profile"])
        commits.add(manifest["commit"])
        manifests.append(file_hash(path / "manifest.json"))
        rows.extend(data)
    if len(profiles) != 1 or len(commits) != 1:
        raise ValueError("Report shards must share a profile and commit")
    smoke = next(iter(profiles)) == "structure-smoke"
    identities = {(row["case_id"], row["condition"], row["method"], row["budget"]) for row in rows}
    if len(identities) != len(rows):
        raise ValueError("Duplicated structural cases")
    for family in FAMILIES:
        matched = {row["seed"] for row in rows if row["family"] == family and row["condition"] == "primary"}
        if len(matched) != (4 if smoke else DRAWS):
            raise ValueError(f"Missing registered draws for {family}")
    curves = curve_table(rows, alpha=ALPHA / 2, mass_ceiling=displacement_ceiling)
    frontiers = frontier_table(curves)
    comparisons, extension = efficiency_bounds(rows, curves)
    win = not smoke and all(value is not None and value >= MASS_WIN for value in extension.values())
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("observations", rows), ("frontier_curves", curves), ("frontiers", frontiers),
                        ("paired_extensions", comparisons)):
        write_csv(output / f"{name}.csv", table)
    heading = ["# Identified planning on held-out logs", "", "| Family | Rule | Point mass | Point gain | Deployments |",
               "| --- | --- | ---: | ---: | ---: |"]
    for row in frontiers:
        heading.append(f"| {row['family']} | {row['method']} | {row['frontier_mass']:.4f} | "
                       f"{row['frontier_gain']:+.4f} | {row['frontier_deployments']} |")
    heading += ["", "## Simultaneous lower bounds on paired frontier extension", ""]
    for family, value in extension.items():
        headline = "no eligible point" if value is None else f"{value:+.4f}"
        heading.append(f"- {family.capitalize()} {headline}")
    status = "met" if win else "not established"
    heading += ["", f"The prespecified 0.10 frontier-extension criterion was {status}.", "",
                "These certificates use the declared structural classes. The observations table includes paired shifts outside those classes."]
    (output / "report.md").write_text("\n".join(heading) + "\n", encoding="utf-8")
    outputs = {path.name: file_hash(path) for path in sorted(output.iterdir()) if path.is_file() and path.name != "manifest.json"}
    write_json(output / "manifest.json", dict(profile=next(iter(profiles)), commit=next(iter(commits)),
               input_manifests=manifests, result=dict(algorithm_win=win, extension_lower=extension), outputs=outputs))
    print(f"Reported {len(rows)} structural policy records in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "freeze", "evaluate", "report"), default="smoke")
    parser.add_argument("--output-dir", type=Path, default=Path("results/structure"))
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--freeze-sha")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("The shard index must be smaller than the shard count.")
    root = args.output_dir
    if args.stage == "smoke":
        evaluated = root / "evaluated"
        digest = freeze(evaluated, None, 0, 1, True)
        evaluate(evaluated, digest)
        report(root / "report", [evaluated])
    elif args.stage == "freeze":
        freeze(root, args.family, args.shard, args.shards, False)
    elif args.stage == "evaluate":
        if not args.freeze_sha:
            parser.error("Provide the frozen manifest digest via --freeze-sha.")
        evaluate(root, args.freeze_sha)
    else:
        if args.input_dir is None:
            parser.error("Reporting requires --input-dir with checked shards.")
        report(root, [path.parent for path in args.input_dir.rglob("manifest.json")])


if __name__ == "__main__":
    main()
