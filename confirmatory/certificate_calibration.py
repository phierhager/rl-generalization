"""Transfer calibration by pooling signed errors in units of their error budget."""

from collections import Counter
from functools import lru_cache

import numpy as np

from .calibration import predictor_factory


SCORES = ("error_budget", "coherent_budget")
CENTERED = "audit_center"
NATIVE = "native_center"


def empirical_errors(rows, field, point_field="point_gain"):
    occupancy = Counter((row["family"], row["dataset_id"]) for row in rows)
    cluster_counts = Counter(family for family, _ in occupancy)
    weights = np.array([1.0 / (cluster_counts[row["family"]] * occupancy[row["family"], row["dataset_id"]])
                        for row in rows])
    weights /= weights.sum()
    errors = np.array([(float(row[point_field]) - float(row["raw_gain"])) / max(float(row[field]), 1e-6)
                       for row in rows])
    order = np.argsort(errors, kind="stable")
    clusters = np.array(list(cluster_counts.values()), dtype=float)
    effective_draws = len(clusters) ** 2 / np.sum(1.0 / clusters)
    return errors[order], weights[order], effective_draws


def budget_predictor_factory(development, centered=False, native=False):
    previous = predictor_factory(development)
    audit = tuple(row for row in development if row["method"] == "audit")

    @lru_cache(maxsize=None)
    def fitted(family, generator, field, point_field):
        eligible = [row for row in audit if row["family"] != family and row["generator"] != generator
                    and row.get(field, "") != "" and row.get(point_field, "") != ""]
        if not eligible:
            return None
        return empirical_errors(eligible, field, point_field)

    specifications = [(name, name, "point_gain") for name in SCORES]
    if centered:
        specifications.append((CENTERED, "error_budget", "audit_center_gain"))
    if native:
        specifications.append((NATIVE, "error_budget", "native_center_gain"))

    def predict(rows, family):
        output = previous(rows, family)
        for row, forecast in zip(rows, output, strict=True):
            generators = ("", row["generator"]) if row["method"] == "audit" else ("",)
            for name, scale_field, point_field in specifications:
                for generator in generators:
                    model = fitted(family, generator, scale_field, point_field)
                    if model is None:
                        continue
                    suffix = "_other_generator" if generator else ""
                    key = name + suffix
                    normalized_errors, weights, draws = model
                    scale = max(row[scale_field], 1e-6)
                    point = row.get(point_field, row["point_gain"])
                    risk = weights[normalized_errors > point / scale].sum()
                    forecast[f"{key}_risk"] = float((risk * draws + 0.5) / (draws + 1.0))
                    forecast[f"{key}_gain"] = float(weights @ np.clip(point - scale * normalized_errors, -1.0, 1.0))
                    forecast[f"{key}_mass"] = row["predicted_mass"]
                    forecast[f"{key}_calibration_draws"] = float(draws)
        return output

    return predict
