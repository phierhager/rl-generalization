"""Generate and validate the on-disk boundary between fitting and evaluation."""

import csv
import hashlib
import json
import os
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from frontier import gain
from .benchmarks import (
    DATASET, FAMILIES, LOG_STEPS, PUBLIC_COHORTS, PUBLIC_DEVELOPMENT, controlled, public_dataset,
)
from .calibration import predictor_factory
from .candidates import CandidateSet, Case
from .certificate import ErrorBudget, audit_rows, split_audit
from .certificate_calibration import budget_predictor_factory
from .dataset_pin import PUBLIC_FILES, PUBLIC_REVISION
from .learner import Encoding, fit_offline
from .native_validation import audited_native_model


DEVELOPMENT_SEED = 41000
HELDOUT_SEED = 51000
DEVELOPMENT_DRAWS = 64
HELDOUT_DRAWS = 256
DIAGNOSTIC_DRAWS = 16
PROFILES = ("smoke", "full", "certificate-smoke", "certificate", "audit-center-smoke", "audit-center",
            "native-center-smoke", "native-center")


def is_full(profile):
    return profile in {"full", "certificate", "audit-center", "native-center"}


def is_certificate(profile):
    return profile in {"certificate-smoke", "certificate"} or is_centered(profile)


def is_centered(profile):
    return profile in {"audit-center-smoke", "audit-center"} or is_native(profile)


def is_native(profile):
    return profile in {"native-center-smoke", "native-center"}


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    fields = sorted({field for row in rows for field in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def cases(profile, split, families, shard=0, shards=1):
    development = split == "development"
    if is_native(profile):
        experiment = "native-center"
        start = 301000 if development else 311000
    elif is_centered(profile):
        experiment = "audit-center"
        start = 201000 if development else 211000
    elif is_certificate(profile):
        experiment = "certificate"
        start = 81000 if development else 91000
    else:
        experiment = "confirmatory"
        start = DEVELOPMENT_SEED if development else HELDOUT_SEED
    make_case = partial(Case, experiment=experiment)
    count = DEVELOPMENT_DRAWS if development else HELDOUT_DRAWS
    if not is_full(profile):
        offset = {"confirmatory": 0, "certificate": 2000, "audit-center": 4000, "native-center": 6000}[experiment]
        start = (1100 if development else 2100) + offset
        count = 2 if development else 4
    for family in families:
        if family == "pendulum":
            if is_full(profile):
                cohorts = range(PUBLIC_DEVELOPMENT) if development else range(PUBLIC_DEVELOPMENT, PUBLIC_COHORTS)
                for index, cohort in enumerate(cohorts):
                    if index % shards == shard:
                        yield make_case(family, split, cohort, 256)
            continue
        for index in range(shard, count, shards):
            seed = start + index
            yield make_case(family, split, seed, 32)
            if development or index >= DIAGNOSTIC_DRAWS:
                continue
            if not is_full(profile):
                if index == 0:
                    yield make_case(family, split, seed, 32, condition="dynamics_shift")
                continue
            yield make_case(family, split, seed, 32, condition="dynamics_shift")
            yield make_case(family, split, seed, 32, condition="start_shift")
            yield make_case(family, split, seed, 32, condition="source_low", source_evidence=0.1)
            yield make_case(family, split, seed, 32, condition="coverage_rare", coverage=0.02)
            yield make_case(family, split, seed, 32, condition="coverage_supported", coverage=0.20)
            for horizon in (16, 32, 64):
                for lookahead in (2, 8, 16):
                    yield make_case(family, split, seed, horizon, lookahead, condition="horizon_lookahead")


def get_fit(case, profile, cache):
    key = case.family, case.seed, case.coverage, case.source_evidence
    if key not in cache:
        if case.family == "pendulum":
            dataset = public_dataset(case.seed, case.experiment)
        else:
            steps = LOG_STEPS if is_full(profile) else 256
            dataset = controlled(case.family, case.seed, case.coverage, case.source_evidence, steps)
        error_budget = None
        if is_certificate(profile):
            fitting, auditing = split_audit(dataset.log, case.family, case.seed)
            fit = fit_offline(case.family, replace(dataset, log=fitting), case.seed)
            audit = None if case.family == "branching" else audit_rows(fit, auditing)
            native = None
            if is_native(profile) and audit is not None:
                native = audited_native_model(fitting, auditing, dataset.initial, max(abs(dataset.actions)))
            error_budget = ErrorBudget(fit, audit, center_audit=is_centered(profile), native=native)
        else:
            fit = fit_offline(case.family, dataset, case.seed)
        cache[key] = fit, dataset.identity, error_budget
    return cache[key]


def freeze_case(root, case, fit, dataset_id, predict=None, error_budget=None):
    candidates = CandidateSet(case, fit, error_budget)
    if case.condition == "primary":
        candidates.primary()
    else:
        candidates.diagnostic()
    case_dir = root / case.key
    case_dir.mkdir(parents=True, exist_ok=True)
    row_metadata = {**asdict(case), "case_id": case.key, "dataset_id": dataset_id,
                    "model_set_size": len(fit.joint)}
    rows = [dict(row_metadata, **row) for row in candidates.rows]
    if case.experiment == "native-center":
        native = error_budget.native
        gains = native.gains(np.stack(candidates.tables), fit.encoding) if native else None
        for row in rows:
            center = row.get("audit_center_gain", row["point_gain"])
            row["native_validated"] = native is not None
            row["native_center_gain"] = center if gains is None else float((center + gains[row["slot"]]) / 2)
    data = case_dir / "policies.npz"
    np.savez_compressed(data, tables=np.stack(candidates.tables), nominal=fit.nominal.transitions,
                        **vars(fit.encoding))
    metadata = case_dir / "candidates.json"
    write_json(metadata, rows)
    files = [data, metadata]
    if predict is not None:
        predictions = case_dir / "predictions.json"
        write_json(predictions, predict(rows, case.family))
        files.append(predictions)
    return {str(path.relative_to(root)): file_hash(path) for path in files}


def verified_file(root, relative, hashes):
    path = root / relative
    if relative not in hashes or file_hash(path) != hashes[relative]:
        raise ValueError(f"Frozen artifact mismatch: {relative}")
    return path


def evaluate_case(root, case_id, hashes, split):
    # The evaluator runs only after policy tables, predictions and configuration are frozen.
    from . import evaluation

    filename = f"{case_id}/candidates.json"
    rows = read_json(verified_file(root, filename, hashes))
    if rows[0]["split"] != split:
        raise ValueError("Frozen candidate split does not match the evaluation split")
    forecasts = {}
    if split == "heldout":
        filename = f"{case_id}/predictions.json"
        predictions = read_json(verified_file(root, filename, hashes))
        forecasts = {row["candidate_id"]: row for row in predictions}
        if len(forecasts) != len(rows) or forecasts.keys() != {row["candidate_id"] for row in rows}:
            raise ValueError("Frozen predictions do not match frozen candidates")
    filename = f"{case_id}/policies.npz"
    with np.load(verified_file(root, filename, hashes), allow_pickle=False) as data:
        encoding = Encoding(*(data[key] for key in ("centers", "location", "scale", "actions", "rare")))
        tables = data["tables"]
        nominal = data["nominal"]
    first = rows[0]
    seed, coverage = first["seed"], first["coverage"]
    world = {"dynamics_shift": "outside", "start_shift": "shifted_start"}.get(first["condition"], "within")
    if first["family"] == "branching":
        values = evaluation.tabular(tables, seed, world, coverage, nominal)
    elif first["family"] == "continuous":
        values = evaluation.continuous(tables, encoding, seed, world, coverage, nominal)
    else:
        values = evaluation.pendulum(tables, encoding, split, nominal, first.get("experiment", "confirmatory"))
    returns, exposure, state_shift, first_step_error = values
    output = []
    for row in rows:
        index = row["slot"]
        raw_gain = gain(float(returns[index]), float(returns[0]))
        raw_mass = float(exposure[index])
        active = row["deployed"]
        forecast = forecasts.get(row["candidate_id"], {})
        output.append(dict(row | forecast, raw_gain=raw_gain, raw_mass=raw_mass,
                           gain=raw_gain if active else 0.0, mass=raw_mass if active else 0.0,
                           state_shift=float(state_shift[index]), first_step_error=float(first_step_error[index]),
                           harmful=bool(active and raw_gain < 0), optimism=row["point_gain"] - raw_gain))
    return output


def checked_observations(directory, split):
    manifest = read_json(directory / "manifest.json")
    if manifest["split"] != split:
        raise ValueError(f"Expected a {split} artifact in {directory}")
    freeze = directory / "freeze.json"
    if file_hash(freeze) != manifest["frozen_sha256"]:
        raise ValueError(f"Frozen manifest mismatch in {directory}")
    table = verified_file(directory, "observations.csv", manifest["outputs"])
    return manifest, read_csv(table)


def package_versions():
    result = {}
    for dependency in ("numpy", "scipy", "minari", "gymnasium", "mujoco", "h5py"):
        try:
            result[dependency] = version(dependency)
        except PackageNotFoundError:
            continue
    return result


def freeze_stage(root, profile, split, families=FAMILIES, shard=0, shards=1, development_dir=None):
    root.mkdir(parents=True, exist_ok=True)
    freeze = root / "freeze.json"
    if freeze.exists():
        raise ValueError(f"Output has a frozen run already: {root}")
    predict = None
    development_hash = None
    commit = os.environ.get("GITHUB_SHA", "local")
    if split == "heldout":
        manifest, development = checked_observations(development_dir, "development")
        if manifest["profile"] != profile or manifest["commit"] != commit:
            raise ValueError("Development and held-out profile and commit must match")
        factory = (partial(budget_predictor_factory, centered=is_centered(profile), native=is_native(profile))
                   if is_certificate(profile) else predictor_factory)
        predict = factory(development)
        development_hash = file_hash(development_dir / "manifest.json")
    candidates_root = root / "frozen"
    hashes = {}
    case_ids = []
    cache = {}
    prior_draw = None
    for case in cases(profile, split, families, shard, shards):
        current_draw = case.family, case.seed
        if prior_draw != current_draw:
            cache.clear()
            prior_draw = current_draw
        fit, dataset_id, error_budget = get_fit(case, profile, cache)
        hashes.update(freeze_case(candidates_root, case, fit, dataset_id, predict, error_budget))
        case_ids.append(case.key)
    if not case_ids:
        raise ValueError("This stage has no cases")
    registered = dict(profile=profile, split=split, commit=commit, cases=case_ids, files=hashes,
                      development_manifest=development_hash, shard=shard, shards=shards,
                      dataset=DATASET, dataset_revision=PUBLIC_REVISION, dataset_sha256=PUBLIC_FILES,
                      packages=package_versions())
    write_json(freeze, registered)
    frozen_sha = file_hash(freeze)
    print(f"Froze {len(case_ids)} {split} cases in {freeze}", flush=True)
    return frozen_sha


def evaluate_stage(root, profile, split, frozen_sha):
    freeze = root / "freeze.json"
    if file_hash(freeze) != frozen_sha:
        raise ValueError("Frozen manifest changed before evaluation")
    frozen = read_json(freeze)
    commit = os.environ.get("GITHUB_SHA", "local")
    if (frozen["profile"], frozen["split"], frozen["commit"]) != (profile, split, commit):
        raise ValueError("Frozen manifest does not describe this evaluation stage")
    rows = []
    for case_id in frozen["cases"]:
        rows.extend(evaluate_case(root / "frozen", case_id, frozen["files"], split))
    if file_hash(freeze) != frozen_sha:
        raise ValueError("Frozen manifest changed during evaluation")
    observations = root / "observations.csv"
    write_csv(observations, rows)
    write_json(root / "manifest.json", dict(profile=profile, split=split, commit=commit,
               cases=len(frozen["cases"]), frozen_sha256=frozen_sha,
               outputs={observations.name: file_hash(observations)}))
    print(f"Evaluated {len(rows)} frozen candidates in {split}", flush=True)


def run_stage(root, profile, split, families=FAMILIES, shard=0, shards=1, development_dir=None):
    frozen_sha = freeze_stage(root, profile, split, families, shard, shards, development_dir)
    evaluate_stage(root, profile, split, frozen_sha)
