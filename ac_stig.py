"""AC-STIG valuation for POI trajectory training data.

The module is deliberately DataFrame-only: it never reads files and computes
all statistics from the supplied training check-ins.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral, Real
from typing import Any, Hashable

import numpy as np
import pandas as pd


CHECKIN_COLUMNS = ("user_id", "trajectory_id", "poi_id", "timestamp")
MISSING_CONTEXT_LABEL = "__MISSING__"
_ENTROPY_TOLERANCE = 1e-12


def _validate_columns(
    frame: pd.DataFrame, required: Iterable[str], frame_name: str
) -> None:
    """Raise a clear error when a DataFrame or required column is missing."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{frame_name} must be a pandas.DataFrame")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{frame_name} is missing required columns: {', '.join(missing)}"
        )


def _is_missing_scalar(value: Any) -> bool:
    """Return whether a scalar is missing, rejecting array-like results."""
    result = pd.isna(value)
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    raise TypeError("expected a scalar value, received an array-like value")


def _validate_non_missing(
    frame: pd.DataFrame, columns: Iterable[str], frame_name: str
) -> None:
    """Reject null identifiers, timestamps, and trajectory identifiers."""
    for column in columns:
        if frame[column].isna().any():
            raise ValueError(f"{frame_name}.{column} contains missing values")


def _validate_positive_integer(value: int, name: str) -> int:
    """Validate and normalize a strictly positive integer parameter."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _validate_lambda_weight(value: float) -> float:
    """Validate and normalize the sequential/context mixture weight."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("lambda_weight must be a real number in [0, 1]")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError("lambda_weight must be finite and in [0, 1]")
    return normalized


def _clip_unit_interval(value: float) -> float:
    """Clip a finite floating-point result to [0, 1]."""
    if not math.isfinite(value):
        raise ArithmeticError("AC-STIG component is not finite")
    return min(1.0, max(0.0, float(value)))


def _validate_checkins(checkins_train: pd.DataFrame) -> None:
    """Validate the common check-in schema and non-null key columns."""
    _validate_columns(checkins_train, CHECKIN_COLUMNS, "checkins_train")
    _validate_non_missing(checkins_train, CHECKIN_COLUMNS, "checkins_train")


def compute_anchor_sequence_value(
    checkins_train: pd.DataFrame,
    min_anchor_checkins: int = 3,
    min_anchor_trajectories: int = 2,
) -> tuple[float, pd.DataFrame, float]:
    """Compute the user-level anchor coverage median ``V_seq``.

    A user/POI pair is an anchor when its check-in count and number of distinct
    trajectories meet both supplied thresholds. Users without anchors remain
    in ``per_user_coverage`` with zero coverage.

    Returns:
        A tuple of ``(v_seq, per_user_coverage, users_without_anchor_ratio)``.
    """
    _validate_checkins(checkins_train)
    min_checkins = _validate_positive_integer(
        min_anchor_checkins, "min_anchor_checkins"
    )
    min_trajectories = _validate_positive_integer(
        min_anchor_trajectories, "min_anchor_trajectories"
    )

    output_columns = [
        "user_id",
        "total_checkins",
        "anchor_count",
        "anchor_checkins",
        "anchor_coverage",
    ]
    if checkins_train.empty:
        return 0.0, pd.DataFrame(columns=output_columns), 0.0

    pair_stats = (
        checkins_train.groupby(["user_id", "poi_id"], sort=False, dropna=False)
        .agg(
            anchor_checkins=("poi_id", "size"),
            trajectory_count=("trajectory_id", "nunique"),
        )
        .reset_index()
    )
    anchors = pair_stats.loc[
        (pair_stats["anchor_checkins"] >= min_checkins)
        & (pair_stats["trajectory_count"] >= min_trajectories)
    ]

    per_user = (
        checkins_train.groupby("user_id", sort=False, dropna=False)
        .size()
        .rename("total_checkins")
        .reset_index()
    )
    anchor_totals = (
        anchors.groupby("user_id", sort=False, dropna=False)
        .agg(
            anchor_count=("poi_id", "size"),
            anchor_checkins=("anchor_checkins", "sum"),
        )
        .reset_index()
    )
    per_user = per_user.merge(
        anchor_totals, on="user_id", how="left", validate="one_to_one"
    )
    per_user[["anchor_count", "anchor_checkins"]] = per_user[
        ["anchor_count", "anchor_checkins"]
    ].fillna(0).astype("int64")
    per_user["anchor_coverage"] = (
        per_user["anchor_checkins"] / per_user["total_checkins"]
    )
    per_user = per_user[output_columns]

    v_seq = float(per_user["anchor_coverage"].median())
    users_without_anchor_ratio = float((per_user["anchor_count"] == 0).mean())
    return v_seq, per_user, users_without_anchor_ratio


def _normalize_context_value(value: Any, feature: str, poi_id: Any) -> Hashable:
    """Convert a missing scalar label and reject undiscretized containers."""
    if isinstance(value, (list, tuple, np.ndarray, pd.Series, dict, set)):
        raise TypeError(
            f"poi_context feature {feature!r} for poi_id {poi_id!r} is array-like; "
            "context features must be pre-discretized scalar labels"
        )
    try:
        if _is_missing_scalar(value):
            return MISSING_CONTEXT_LABEL
    except TypeError as exc:
        raise TypeError(
            f"poi_context feature {feature!r} for poi_id {poi_id!r} must be "
            "a pre-discretized scalar label"
        ) from exc
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(
            f"poi_context feature {feature!r} for poi_id {poi_id!r} is not hashable"
        ) from exc
    return value


def build_joint_context_labels(
    poi_context: pd.DataFrame, selected_features: list[str]
) -> pd.DataFrame:
    """Build ordered tuple-valued context labels, one for each POI.

    Missing feature values become ``"__MISSING__"``. Array-like feature values
    are rejected because AC-STIG requires pre-discretized scalar labels. If no
    features are selected, every POI receives the empty tuple.
    """
    _validate_columns(poi_context, ["poi_id"], "poi_context")
    if not isinstance(selected_features, list) or not all(
        isinstance(feature, str) for feature in selected_features
    ):
        raise TypeError("selected_features must be a list[str]")
    if len(set(selected_features)) != len(selected_features):
        raise ValueError("selected_features must not contain duplicates")
    if "poi_id" in selected_features:
        raise ValueError("poi_id cannot be used as a context feature")
    _validate_columns(poi_context, selected_features, "poi_context")
    _validate_non_missing(poi_context, ["poi_id"], "poi_context")
    if poi_context["poi_id"].duplicated().any():
        duplicate = poi_context.loc[poi_context["poi_id"].duplicated(), "poi_id"].iloc[0]
        raise ValueError(f"poi_context contains duplicate poi_id: {duplicate!r}")

    output = poi_context[["poi_id"]].copy()
    if not selected_features:
        output["joint_label"] = [()] * len(output)
        return output

    joint_labels: list[tuple[Hashable, ...]] = []
    for row in poi_context[["poi_id", *selected_features]].itertuples(
        index=False, name=None
    ):
        poi_id, *values = row
        joint_labels.append(
            tuple(
                _normalize_context_value(value, feature, poi_id)
                for feature, value in zip(selected_features, values)
            )
        )
    output["joint_label"] = joint_labels
    return output


def _unique_hashable_pois(training_pois: Iterable[Hashable]) -> list[Hashable]:
    """Return distinct training POIs in encounter order with scalar validation."""
    unique: list[Hashable] = []
    seen: set[Hashable] = set()
    for poi_id in training_pois:
        try:
            if _is_missing_scalar(poi_id):
                raise ValueError("training_pois contains a missing poi_id")
            hash(poi_id)
        except TypeError as exc:
            raise TypeError("training_pois must contain hashable scalar POI IDs") from exc
        if poi_id not in seen:
            seen.add(poi_id)
            unique.append(poi_id)
    return unique


def _joint_label_mapping(
    poi_joint_labels: pd.DataFrame | pd.Series | Mapping[Hashable, Hashable],
) -> dict[Hashable, Hashable]:
    """Normalize supported POI-to-joint-label containers to a dictionary."""
    if isinstance(poi_joint_labels, pd.DataFrame):
        _validate_columns(
            poi_joint_labels, ["poi_id", "joint_label"], "poi_joint_labels"
        )
        _validate_non_missing(poi_joint_labels, ["poi_id"], "poi_joint_labels")
        if poi_joint_labels["poi_id"].duplicated().any():
            raise ValueError("poi_joint_labels contains duplicate poi_id values")
        items = zip(poi_joint_labels["poi_id"], poi_joint_labels["joint_label"])
    elif isinstance(poi_joint_labels, pd.Series):
        if poi_joint_labels.index.has_duplicates:
            raise ValueError("poi_joint_labels Series has duplicate POI IDs")
        items = poi_joint_labels.items()
    elif isinstance(poi_joint_labels, Mapping):
        items = poi_joint_labels.items()
    else:
        raise TypeError(
            "poi_joint_labels must be a DataFrame, Series, or mapping from POI to label"
        )

    mapping: dict[Hashable, Hashable] = {}
    for poi_id, label in items:
        try:
            if _is_missing_scalar(poi_id):
                raise ValueError("poi_joint_labels contains a missing poi_id")
            hash(poi_id)
            hash(label)
        except TypeError as exc:
            raise TypeError("POI IDs and joint labels must be hashable scalars/tuples") from exc
        mapping[poi_id] = label
    return mapping


def compute_r_poi(
    training_pois: Iterable[Hashable],
    poi_joint_labels: pd.DataFrame | pd.Series | Mapping[Hashable, Hashable],
    n_selected_features: int = 1,
) -> float:
    """Compute feature-count-penalized POI context resolution ``R_poi``.

    The unpenalized entropy reduction is multiplied by ``1 / sqrt(k)``, where
    ``k`` is ``n_selected_features``. The empty feature set (``k=0``) returns
    zero.
    """
    if (
        isinstance(n_selected_features, bool)
        or not isinstance(n_selected_features, Integral)
        or n_selected_features < 0
    ):
        raise ValueError("n_selected_features must be a non-negative integer")
    unique_pois = _unique_hashable_pois(training_pois)
    n_pois = len(unique_pois)
    if n_pois <= 1:
        return 0.0

    label_by_poi = _joint_label_mapping(poi_joint_labels)
    missing = [poi_id for poi_id in unique_pois if poi_id not in label_by_poi]
    if missing:
        preview = ", ".join(repr(value) for value in missing[:5])
        raise ValueError(
            f"poi_context has no joint label for {len(missing)} training POI(s): {preview}"
        )

    group_counts = Counter(label_by_poi[poi_id] for poi_id in unique_pois)
    h_poi_base = math.log(n_pois)
    h_poi_res = sum(
        (count / n_pois) * math.log(count) for count in group_counts.values()
    )
    unpenalized = _clip_unit_interval(1.0 - h_poi_res / h_poi_base)
    if n_selected_features == 0:
        return 0.0
    return unpenalized / math.sqrt(int(n_selected_features))


def _parse_timestamps(values: pd.Series) -> pd.Series:
    """Parse heterogeneous timestamps to comparable UTC values."""
    try:
        return pd.to_datetime(values, utc=True, errors="raise", format="mixed")
    except (TypeError, ValueError):
        try:
            return pd.to_datetime(values, utc=True, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("checkins_train.timestamp contains invalid timestamps") from exc


def build_transitions(checkins_train: pd.DataFrame) -> pd.DataFrame:
    """Build consecutive within-trajectory POI transitions in timestamp order.

    If an input ``joint_label`` column is present, its source-row value becomes
    ``source_joint_label``. Otherwise all source labels default to ``()``; this
    is the appropriate standalone behavior for an empty selected-feature set.
    Timestamp ties are resolved stably by original input order.
    """
    _validate_checkins(checkins_train)
    output_columns = [
        "user_id",
        "trajectory_id",
        "source_poi",
        "target_poi",
        "source_joint_label",
    ]
    if checkins_train.empty:
        return pd.DataFrame(columns=output_columns)

    ordered = checkins_train.copy()
    if "joint_label" not in ordered.columns:
        ordered["joint_label"] = [()] * len(ordered)
    else:
        for label in ordered["joint_label"]:
            if not isinstance(label, tuple):
                raise TypeError("checkins_train.joint_label values must be tuples")
    ordered["_ac_stig_timestamp"] = _parse_timestamps(ordered["timestamp"])
    ordered["_ac_stig_input_order"] = np.arange(len(ordered))
    try:
        ordered = ordered.sort_values(
            [
                "user_id",
                "trajectory_id",
                "_ac_stig_timestamp",
                "_ac_stig_input_order",
            ],
            kind="stable",
        )
    except TypeError as exc:
        raise TypeError(
            "user_id and trajectory_id values must be mutually sortable within each column"
        ) from exc

    records: list[dict[str, Any]] = []
    for (user_id, trajectory_id), group in ordered.groupby(
        ["user_id", "trajectory_id"], sort=False, dropna=False
    ):
        poi_sequence = group["poi_id"].tolist()
        label_sequence = group["joint_label"].tolist()
        records.extend(
            {
                "user_id": user_id,
                "trajectory_id": trajectory_id,
                "source_poi": poi_sequence[index],
                "target_poi": poi_sequence[index + 1],
                "source_joint_label": label_sequence[index],
            }
            for index in range(len(poi_sequence) - 1)
        )
    return pd.DataFrame.from_records(records, columns=output_columns)


def compute_r_next(transitions: pd.DataFrame) -> float:
    """Compute normalized next-POI uncertainty reduction ``R_next``."""
    required = ["target_poi", "source_joint_label"]
    _validate_columns(transitions, required, "transitions")
    if transitions.empty:
        return 0.0
    _validate_non_missing(transitions, required, "transitions")

    targets = transitions["target_poi"].tolist()
    source_labels = transitions["source_joint_label"].tolist()
    try:
        target_counts = Counter(targets)
        source_counts = Counter(source_labels)
        joint_counts = Counter(zip(source_labels, targets))
    except TypeError as exc:
        raise TypeError(
            "transitions target POIs and source joint labels must be hashable"
        ) from exc

    n_transitions = len(transitions)
    h_next_base = -sum(
        (count / n_transitions) * math.log(count / n_transitions)
        for count in target_counts.values()
    )
    if h_next_base <= _ENTROPY_TOLERANCE:
        return 0.0

    targets_by_source: dict[Hashable, Counter[Hashable]] = defaultdict(Counter)
    for (source_label, target), count in joint_counts.items():
        targets_by_source[source_label][target] = count

    h_next_res = 0.0
    for source_label, source_count in source_counts.items():
        h_group = -sum(
            (count / source_count) * math.log(count / source_count)
            for count in targets_by_source[source_label].values()
        )
        h_next_res += (source_count / n_transitions) * h_group
    return _clip_unit_interval(1.0 - h_next_res / h_next_base)


def compute_ac_stig(
    checkins_train: pd.DataFrame,
    poi_context: pd.DataFrame,
    selected_features: list[str],
    min_anchor_checkins: int = 3,
    min_anchor_trajectories: int = 2,
    lambda_weight: float = 0.65,
) -> dict[str, Any]:
    """Compute all AC-STIG components and training-only diagnostics.

    ``V_total = lambda_weight * V_seq + (1 - lambda_weight) * V_ctx`` and
    ``V_ctx = R_poi * R_next``. Natural logarithms are used throughout the
    context component. ``R_poi`` is the raw POI entropy reduction multiplied
    by the reciprocal square root of the number of selected features.
    """
    _validate_checkins(checkins_train)
    lambda_weight = _validate_lambda_weight(lambda_weight)
    poi_joint_labels = build_joint_context_labels(poi_context, selected_features)
    label_by_poi = _joint_label_mapping(poi_joint_labels)
    training_pois = _unique_hashable_pois(checkins_train["poi_id"].tolist())
    missing_context_pois = [
        poi_id for poi_id in training_pois if poi_id not in label_by_poi
    ]
    if missing_context_pois:
        preview = ", ".join(repr(value) for value in missing_context_pois[:5])
        raise ValueError(
            "poi_context must contain exactly one row for every training POI; "
            f"missing {len(missing_context_pois)} POI(s): {preview}"
        )

    v_seq, _per_user_coverage, users_without_anchor_ratio = (
        compute_anchor_sequence_value(
            checkins_train,
            min_anchor_checkins=min_anchor_checkins,
            min_anchor_trajectories=min_anchor_trajectories,
        )
    )
    r_poi_unpenalized = compute_r_poi(training_pois, poi_joint_labels)
    r_poi = compute_r_poi(
        training_pois,
        poi_joint_labels,
        n_selected_features=len(selected_features),
    )

    labeled_checkins = checkins_train.copy()
    labeled_checkins["joint_label"] = [
        label_by_poi[poi_id] for poi_id in labeled_checkins["poi_id"]
    ]
    transitions = build_transitions(labeled_checkins)
    r_next = compute_r_next(transitions)

    poi_group_counts = Counter(label_by_poi[poi_id] for poi_id in training_pois)
    transition_group_counts = Counter(transitions["source_joint_label"].tolist())
    n_context_groups = len(poi_group_counts)
    singleton_group_ratio = (
        sum(count == 1 for count in poi_group_counts.values()) / n_context_groups
        if n_context_groups
        else 0.0
    )
    median_pois_per_group = (
        float(statistics.median(poi_group_counts.values()))
        if poi_group_counts
        else 0.0
    )
    median_transitions_per_group = (
        float(statistics.median(transition_group_counts.values()))
        if transition_group_counts
        else 0.0
    )

    v_ctx = r_poi * r_next
    v_total = lambda_weight * v_seq + (1.0 - lambda_weight) * v_ctx
    return {
        "selected_features": list(selected_features),
        "lambda_weight": lambda_weight,
        "n_users": int(checkins_train["user_id"].nunique()),
        "n_pois": len(training_pois),
        "n_transitions": len(transitions),
        "n_context_groups": n_context_groups,
        "singleton_group_ratio": float(singleton_group_ratio),
        "median_pois_per_group": median_pois_per_group,
        "median_transitions_per_group": median_transitions_per_group,
        "users_without_anchor_ratio": users_without_anchor_ratio,
        "v_seq": v_seq,
        "r_poi_unpenalized": r_poi_unpenalized,
        "r_poi": r_poi,
        "r_next": r_next,
        "v_ctx": v_ctx,
        "v_total": v_total,
    }


__all__ = [
    "build_joint_context_labels",
    "build_transitions",
    "compute_ac_stig",
    "compute_anchor_sequence_value",
    "compute_r_next",
    "compute_r_poi",
]
