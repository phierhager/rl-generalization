"""Transfer tests for risk and frontier predictors."""

from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


COMMON = ("point_gain", "predicted_mass", "budget", "horizon")
FEATURES = {
    "coverage": (*COMMON, "coverage_score"),
    "disagreement": (*COMMON, "model_uncertainty", "policy_disagreement"),
    "joint_margin": (*COMMON, "coverage_score", "model_uncertainty", "policy_disagreement", "joint_margin"),
}


def design(rows, names):
    return np.array([[float(row[name]) for name in names] for row in rows])


def make_model(training, names):
    if not training:
        return None
    raw = design(training, names)
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0), 1e-4)
    inputs = np.column_stack((np.ones(len(raw)), (raw - center) / scale))
    harmful = np.array([float(row["raw_gain"]) < 0 for row in training], dtype=float)
    # Shrink extreme frequencies and regularize slopes. Training rows are development candidates only.
    targets = (harmful * 0.99) + 0.005
    penalty = 0.02

    def objective(weights):
        logits = inputs @ weights
        losses = np.logaddexp(0.0, logits) - targets * logits
        loss = losses.mean() + penalty * (weights[1:] @ weights[1:]) / 2
        gradient = inputs.T @ (expit(logits) - targets) / len(raw)
        gradient[1:] += penalty * weights[1:]
        return loss, gradient

    optimizer = minimize(objective, np.zeros(inputs.shape[1]), jac=True, method="L-BFGS-B")
    if not optimizer.success:
        raise RuntimeError(f"Risk predictor optimization failed: {optimizer.message}")
    continuous = np.array([[float(row["raw_gain"]), float(row["raw_mass"])] for row in training])
    gram = inputs.T @ inputs + np.eye(inputs.shape[1]) * len(inputs) * penalty
    regression = np.linalg.solve(gram, inputs.T @ continuous)
    return center, scale, optimizer.x, regression


def predictor_factory(development):
    audit = tuple(row for row in development if row["method"] == "audit")
    if any(row["split"] != "development" for row in development):
        raise ValueError("Calibration requires development data only")

    @lru_cache(maxsize=None)
    def models(family, generator):
        training = [row for row in audit if row["family"] != family and row["generator"] != generator]
        families = sorted({row["family"] for row in training})
        return {key: make_model(training, names) for key, names in FEATURES.items()}, families, len(training)

    def predict(rows, family):
        output = [dict(candidate_id=row["candidate_id"]) for row in rows]
        for generator in ("", "model", "value"):
            if generator:
                indices = [i for i, row in enumerate(rows) if row["method"] == "audit" and row["generator"] == generator]
            else:
                indices = list(range(len(rows)))
            if not indices:
                continue
            fitted, families, count = models(family, generator)
            suffix = "_other_generator" if generator else ""
            for name, model in fitted.items():
                key = name + suffix
                if model is not None:
                    center, scale, weights, regression = model
                    inputs = np.column_stack((np.ones(len(indices)),
                                              (design([rows[i] for i in indices], FEATURES[name]) - center) / scale))
                    risks = expit(inputs @ weights)
                    outcomes = np.clip(inputs @ regression, (-1.0, 0.0), (1.0, 1.0))
                    for j, index in enumerate(indices):
                        output[index].update({f"{key}_risk": float(risks[j]),
                                              f"{key}_gain": float(outcomes[j, 0]),
                                              f"{key}_mass": float(outcomes[j, 1])})
                for index in indices:
                    output[index].update({f"{key}_training_families": ",".join(families),
                                          f"{key}_training_candidates": count})
        return output

    return predict
