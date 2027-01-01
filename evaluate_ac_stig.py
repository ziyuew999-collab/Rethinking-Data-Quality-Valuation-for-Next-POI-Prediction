"""Evaluate AC-STIG on the four benchmark POI datasets.

Continuous/vector POI context is discretized on training POIs only:

* category (C): exact category ID;
* geography (G): KMeans (k=80) over latitude/longitude;
* hour (H): row-normalized 24-dimensional frequency followed by KMeans (k=64);
* interval (I): row-normalized 4-dimensional vector followed by KMeans (k=24).

By default, this script evaluates all contextual feature combinations (including
the empty feature set) across all four datasets with lambda=0.65 and prints the
four primary heterogeneous dataset scores reported in the paper.
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ac_stig import (
    build_joint_context_labels,
    build_transitions,
    compute_anchor_sequence_value,
    compute_r_next,
    compute_r_poi,
)


DATASETS = {
    "tokyo": (Path("datasets/tokyo/train.csv"), Path("datasets/tokyo/poi.csv")),
    "nyc": (Path("datasets/nyc/train.csv"), Path("datasets/nyc/poi.csv")),
    "moscow": (Path("datasets/moscow/train.csv"), Path("datasets/moscow/poi.csv")),
    "california": (
        Path("datasets/california/train.csv"),
        Path("datasets/california/poi.csv"),
    ),
}

# Primary heterogeneous feature schemas reported in Table 1 / Table 2 of the paper.
PAPER_PRIMARY_SCHEMAS = {
    "nyc": "cat",
    "tokyo": "<empty>",
    "moscow": "geo+hour",
    "california": "cat+geo+hour+interval",
}

FEATURE_LABELS = {
    "cat": "cat_label",
    "geo": "geo_label",
    "hour": "hour_label",
    "interval": "interval_label",
}


def normalize_rows(values: np.ndarray) -> np.ndarray:
    """L1-normalize rows, retaining an all-zero row as all zeros."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError("context vectors must form a two-dimensional matrix")
    row_sums = array.sum(axis=1, keepdims=True)
    return np.divide(
        array, row_sums, out=np.zeros_like(array), where=np.abs(row_sums) > 1e-12
    )


def parse_vector(value: Any, expected_length: int, column: str, poi_id: str) -> np.ndarray:
    """Parse and validate one serialized fixed-length numeric vector."""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(
                f"invalid {column} for poi_id {poi_id!r}: not a Python-style list"
            ) from exc
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid numeric {column} for poi_id {poi_id!r}") from exc
    if vector.shape != (expected_length,):
        raise ValueError(
            f"{column} for poi_id {poi_id!r} must have length {expected_length}, "
            f"got shape {vector.shape}"
        )
    if not np.isfinite(vector).all():
        raise ValueError(f"{column} for poi_id {poi_id!r} contains non-finite values")
    return vector


def cluster_labels(values: np.ndarray, requested_clusters: int, seed: int) -> np.ndarray:
    """Return deterministic KMeans labels; invalid rows receive missing bin -1."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError("KMeans features must be a two-dimensional matrix")
    if requested_clusters < 1:
        raise ValueError("requested_clusters must be >= 1")
    labels = np.full(len(array), -1, dtype=int)
    valid_mask = np.isfinite(array).all(axis=1)
    valid = array[valid_mask]
    if len(valid) == 0:
        return labels
    n_clusters = min(int(requested_clusters), len(valid))
    if n_clusters == 1:
        labels[valid_mask] = 0
        return labels
    labels[valid_mask] = KMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=10,
    ).fit_predict(valid)
    return labels


def load_training_pair(
    train_path: Path, poi_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate one training/context pair using string POI identifiers."""
    checkins = pd.read_csv(
        train_path,
        usecols=["user_id", "trajectory_id", "POI_id", "UTC_time"],
        dtype={"POI_id": str},
    ).rename(columns={"POI_id": "poi_id", "UTC_time": "timestamp"})
    return checkins, load_training_context(poi_path, pd.unique(checkins["poi_id"]))


def load_training_context(poi_path: Path, training_pois: np.ndarray) -> pd.DataFrame:
    """Load context in training POI encounter order."""
    raw_context = pd.read_csv(
        poi_path,
        usecols=[
            "poi_id",
            "poi_catid",
            "latitude",
            "longitude",
            "hour_vector_24",
            "hour_vector_4",
        ],
        dtype={"poi_id": str, "poi_catid": str},
    )
    if raw_context["poi_id"].isna().any():
        raise ValueError(f"{poi_path} contains missing poi_id values")
    if raw_context["poi_id"].duplicated().any():
        raise ValueError(f"{poi_path} contains duplicate poi_id values")

    context_by_poi = raw_context.set_index("poi_id", drop=False)
    missing = [poi_id for poi_id in training_pois if poi_id not in context_by_poi.index]
    if missing:
        raise ValueError(
            f"{poi_path} is missing context for {len(missing)} training POI(s)"
        )
    # Reindexing removes non-training POIs and guarantees deterministic encounter order.
    return context_by_poi.loc[training_pois].reset_index(drop=True)


def discretize_poi_context(
    raw_context: pd.DataFrame,
    geo_clusters: int = 80,
    hour_clusters: int = 64,
    interval_clusters: int = 24,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Create scalar labels for all four AC-STIG context features."""
    required = [
        "poi_id",
        "poi_catid",
        "latitude",
        "longitude",
        "hour_vector_24",
        "hour_vector_4",
    ]
    missing = [column for column in required if column not in raw_context]
    if missing:
        raise ValueError(f"raw_context is missing columns: {', '.join(missing)}")
    if raw_context["poi_id"].duplicated().any():
        raise ValueError("raw_context contains duplicate poi_id values")
    if raw_context[["poi_id", "poi_catid"]].isna().any().any():
        raise ValueError("raw_context contains missing POI or category values")

    context = pd.DataFrame(
        {
            "poi_id": raw_context["poi_id"].astype(str),
            "cat_label": raw_context["poi_catid"].astype(str),
        }
    )
    geo_values = raw_context[["latitude", "longitude"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    hour_values = np.stack(
        [
            parse_vector(value, 24, "hour_vector_24", str(poi_id))
            for poi_id, value in zip(raw_context["poi_id"], raw_context["hour_vector_24"])
        ]
    )
    interval_values = np.stack(
        [
            parse_vector(value, 4, "hour_vector_4", str(poi_id))
            for poi_id, value in zip(raw_context["poi_id"], raw_context["hour_vector_4"])
        ]
    )

    context["geo_label"] = cluster_labels(geo_values, geo_clusters, seed)
    context["hour_label"] = cluster_labels(
        normalize_rows(hour_values), hour_clusters, seed
    )
    context["interval_label"] = cluster_labels(
        normalize_rows(interval_values), interval_clusters, seed
    )
    metadata = {
        "cat": {
            "type": "exact",
            "requested_bins": None,
            "actual_bins": int(context["cat_label"].nunique()),
        },
        "geo": {
            "type": "kmeans_lat_lon",
            "requested_bins": geo_clusters,
            "actual_kmeans_bins": int(
                context.loc[context["geo_label"] >= 0, "geo_label"].nunique()
            ),
            "missing_bin": -1,
            "missing_pois": int((context["geo_label"] < 0).sum()),
        },
        "hour": {
            "type": "l1_normalize_then_kmeans",
            "requested_bins": hour_clusters,
            "actual_bins": int(context["hour_label"].nunique()),
        },
        "interval": {
            "type": "l1_normalize_then_kmeans",
            "requested_bins": interval_clusters,
            "actual_bins": int(context["interval_label"].nunique()),
        },
    }
    return context, metadata


def feature_combinations(max_combo_size: int = 4) -> list[tuple[str, ...]]:
    """Enumerate feature combinations in fixed cat/geo/hour/interval order."""
    features = tuple(FEATURE_LABELS)
    if not 1 <= max_combo_size <= len(features):
        raise ValueError(f"max_combo_size must be between 1 and {len(features)}")
    return [
        combo
        for size in range(1, max_combo_size + 1)
        for combo in itertools.combinations(features, size)
    ]


def _context_diagnostics(
    training_pois: list[str],
    label_by_poi: dict[str, tuple],
    transitions: pd.DataFrame,
    min_group_size: int,
) -> dict[str, float | int]:
    """Compute group sparsity and support diagnostics."""
    poi_group_counts = Counter(label_by_poi[poi] for poi in training_pois)
    transition_group_counts = Counter(transitions["source_joint_label"])
    n_groups = len(poi_group_counts)
    singleton_ratio = (
        sum(count == 1 for count in poi_group_counts.values()) / n_groups
        if n_groups
        else 0.0
    )
    supported_events = sum(
        count for count in transition_group_counts.values() if count >= min_group_size
    )
    return {
        "n_context_groups": n_groups,
        "singleton_group_ratio": float(singleton_ratio),
        "median_pois_per_group": (
            float(statistics.median(poi_group_counts.values()))
            if poi_group_counts
            else 0.0
        ),
        "median_transitions_per_group": (
            float(statistics.median(transition_group_counts.values()))
            if transition_group_counts
            else 0.0
        ),
        "eligible_event_ratio": (
            float(supported_events / len(transitions)) if len(transitions) else 0.0
        ),
    }


def evaluate_dataset_combinations(
    dataset: str,
    checkins: pd.DataFrame,
    context: pd.DataFrame,
    max_combo_size: int = 4,
    min_anchor_checkins: int = 3,
    min_anchor_trajectories: int = 2,
    min_group_size: int = 2,
    include_baseline: bool = True,
    lambda_weight: float = 0.65,
) -> pd.DataFrame:
    """Evaluate AC-STIG for all requested context combinations on one dataset."""
    if isinstance(lambda_weight, bool) or not isinstance(
        lambda_weight, (int, float, np.integer, np.floating)
    ):
        raise TypeError("lambda_weight must be a real number in [0, 1]")
    lambda_weight = float(lambda_weight)
    if not np.isfinite(lambda_weight) or not 0.0 <= lambda_weight <= 1.0:
        raise ValueError("lambda_weight must be finite and in [0, 1]")
    v_seq, _per_user, users_without_anchor_ratio = compute_anchor_sequence_value(
        checkins,
        min_anchor_checkins=min_anchor_checkins,
        min_anchor_trajectories=min_anchor_trajectories,
    )
    base_transitions = build_transitions(checkins)
    training_pois = context["poi_id"].tolist()
    combinations = feature_combinations(max_combo_size)
    if include_baseline:
        combinations = [(), *combinations]

    rows: list[dict[str, Any]] = []
    for combo in combinations:
        selected_features = [FEATURE_LABELS[name] for name in combo]
        joint_labels = build_joint_context_labels(context, selected_features)
        label_by_poi = dict(
            zip(joint_labels["poi_id"], joint_labels["joint_label"])
        )
        r_poi_unpenalized = compute_r_poi(training_pois, joint_labels)
        r_poi = compute_r_poi(
            training_pois,
            joint_labels,
            n_selected_features=len(combo),
        )
        transitions = base_transitions.copy()
        transitions["source_joint_label"] = transitions["source_poi"].map(label_by_poi)
        if transitions["source_joint_label"].isna().any():
            raise ValueError("a transition source POI has no context label")
        r_next = compute_r_next(transitions)
        v_ctx = r_poi * r_next
        rows.append(
            {
                "dataset": dataset,
                "combo": "+".join(combo) if combo else "<empty>",
                "num_features": len(combo),
                "lambda_weight": lambda_weight,
                "selected_features": json.dumps(selected_features),
                "n_users": int(checkins["user_id"].nunique()),
                "n_pois": len(training_pois),
                "n_transitions": len(transitions),
                **_context_diagnostics(
                    training_pois, label_by_poi, transitions, min_group_size
                ),
                "users_without_anchor_ratio": users_without_anchor_ratio,
                "v_seq": v_seq,
                "r_poi_unpenalized": r_poi_unpenalized,
                "r_poi": r_poi,
                "r_next": r_next,
                "v_ctx": v_ctx,
                "v_total": (
                    lambda_weight * v_seq + (1.0 - lambda_weight) * v_ctx
                ),
            }
        )

    return pd.DataFrame(rows)


def evaluate_all(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, discretize, and evaluate all configured datasets."""
    frames: list[pd.DataFrame] = []
    all_metadata: dict[str, Any] = {}
    selected = args.datasets if args.datasets else list(DATASETS)
    for dataset in selected:
        train_path, poi_path = DATASETS[dataset]
        train_path = args.data_root / train_path
        poi_path = args.data_root / poi_path
        checkins, raw_context = load_training_pair(train_path, poi_path)
        context, feature_metadata = discretize_poi_context(
            raw_context,
            geo_clusters=args.geo_clusters,
            hour_clusters=args.hour_clusters,
            interval_clusters=args.interval_clusters,
            seed=args.seed,
        )
        all_metadata[dataset] = {
            "train_file": str(train_path),
            "poi_context_file": str(poi_path),
            "training_pois_only": True,
            "features": feature_metadata,
        }
        frames.append(
            evaluate_dataset_combinations(
                dataset,
                checkins,
                context,
                max_combo_size=args.max_combo_size,
                min_anchor_checkins=args.min_anchor_checkins,
                min_anchor_trajectories=args.min_anchor_trajectories,
                min_group_size=args.min_group_size,
                lambda_weight=args.lambda_weight,
            )
        )
    return pd.concat(frames, ignore_index=True), all_metadata


def parse_args() -> argparse.Namespace:
    """Parse reproducible evaluation settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("."),
        help="Repository root directory containing datasets/.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=None,
        help="Subset of datasets to evaluate (default: all four).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to write CSV scores and metadata JSON.",
    )
    parser.add_argument("--max-combo-size", type=int, default=4)
    parser.add_argument("--geo-clusters", type=int, default=80)
    parser.add_argument("--hour-clusters", type=int, default=64)
    parser.add_argument("--interval-clusters", type=int, default=24)
    parser.add_argument("--min-anchor-checkins", type=int, default=3)
    parser.add_argument("--min-anchor-trajectories", type=int, default=2)
    parser.add_argument("--min-group-size", type=int, default=2)
    parser.add_argument("--lambda-weight", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Run AC-STIG evaluation and save full scores and metadata."""
    args = parse_args()
    results, metadata = evaluate_all(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "ac_stig_scores.csv"
    metadata_path = args.output_dir / "feature_bins.json"
    results.to_csv(results_path, index=False, float_format="%.6f")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    primary_rows = []
    for ds, combo in PAPER_PRIMARY_SCHEMAS.items():
        match = results[(results["dataset"] == ds) & (results["combo"] == combo)]
        if not match.empty:
            primary_rows.append(match.iloc[0])
    if primary_rows:
        primary_df = pd.DataFrame(primary_rows)[
            ["dataset", "combo", "v_seq", "r_poi", "r_next", "v_ctx", "v_total"]
        ]
        print("\n=== Primary Heterogeneous Dataset Scores (Paper Table 2) ===")
        print(primary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nSaved all {len(results)} feature-combination rows to {results_path}")
    print(f"Saved discretization metadata to {metadata_path}")


if __name__ == "__main__":
    main()
