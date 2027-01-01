import math

import numpy as np
import pandas as pd
import pytest

from ac_stig import (
    build_joint_context_labels,
    build_transitions,
    compute_ac_stig,
    compute_anchor_sequence_value,
    compute_r_next,
    compute_r_poi,
)


def _checkins(rows):
    return pd.DataFrame(
        rows, columns=["user_id", "trajectory_id", "poi_id", "timestamp"]
    )


def test_anchor_sequence_value_keeps_users_without_anchors():
    checkins = _checkins(
        [
            (1, "t1", "A", "2024-01-01T00:00:00Z"),
            (1, "t1", "A", "2024-01-01T01:00:00Z"),
            (1, "t2", "A", "2024-01-02T00:00:00Z"),
            (1, "t2", "B", "2024-01-02T01:00:00Z"),
            (2, "t3", "B", "2024-01-03T00:00:00Z"),
            (2, "t3", "B", "2024-01-03T01:00:00Z"),
        ]
    )

    v_seq, per_user, no_anchor_ratio = compute_anchor_sequence_value(checkins)

    assert per_user["user_id"].tolist() == [1, 2]
    assert per_user["anchor_coverage"].tolist() == pytest.approx([0.75, 0.0])
    assert per_user["anchor_count"].tolist() == [1, 0]
    assert v_seq == pytest.approx(0.375)
    assert no_anchor_ratio == pytest.approx(0.5)


def test_joint_labels_preserve_feature_order_and_replace_missing_values():
    context = pd.DataFrame(
        {
            "poi_id": ["A", "B"],
            "geo_label": ["north", None],
            "cat_label": [2, 3],
        }
    )
    labels = build_joint_context_labels(context, ["cat_label", "geo_label"])
    assert labels["joint_label"].tolist() == [
        (2, "north"),
        (3, "__MISSING__"),
    ]

    empty = build_joint_context_labels(context, [])
    assert empty["joint_label"].tolist() == [(), ()]


@pytest.mark.parametrize(
    "bad_value",
    [[0.1, 0.2], np.array([0.1, 0.2]), (0.1, 0.2)],
)
def test_joint_labels_reject_undiscretized_array_like_values(bad_value):
    context = pd.DataFrame({"poi_id": ["A"], "geo_label": [bad_value]})
    with pytest.raises(TypeError, match="pre-discretized scalar"):
        build_joint_context_labels(context, ["geo_label"])


def test_joint_labels_reject_duplicate_pois_and_missing_features():
    duplicate = pd.DataFrame({"poi_id": ["A", "A"], "cat_label": [1, 2]})
    with pytest.raises(ValueError, match="duplicate poi_id"):
        build_joint_context_labels(duplicate, ["cat_label"])
    with pytest.raises(ValueError, match="missing required columns"):
        build_joint_context_labels(duplicate[["poi_id"]], ["cat_label"])


def test_r_poi_matches_definition_and_uses_distinct_training_pois():
    labels = pd.DataFrame(
        {
            "poi_id": ["A", "B", "C", "unused"],
            "joint_label": [("x",), ("x",), ("y",), ("z",)],
        }
    )
    expected = 1.0 - ((2 / 3) * math.log(2)) / math.log(3)
    assert compute_r_poi(["A", "A", "B", "C"], labels) == pytest.approx(expected)
    assert compute_r_poi(
        ["A", "A", "B", "C"], labels, n_selected_features=2
    ) == pytest.approx(expected / math.sqrt(2))
    assert compute_r_poi(
        ["A", "A", "B", "C"], labels, n_selected_features=0
    ) == 0.0
    assert compute_r_poi(["A"], labels) == 0.0


def test_transitions_sort_and_never_cross_trajectory_boundaries():
    checkins = _checkins(
        [
            (1, "t1", "B", "2024-01-01T02:00:00Z"),
            (1, "t2", "X", "2024-01-01T00:00:00Z"),
            (1, "t1", "A", "2024-01-01T01:00:00Z"),
            (2, "t3", "M", "2024-01-01T00:00:00Z"),
            (2, "t3", "N", "2024-01-01T01:00:00Z"),
        ]
    )
    checkins["joint_label"] = [("b",), ("x",), ("a",), ("m",), ("n",)]
    transitions = build_transitions(checkins)

    assert list(
        transitions[["source_poi", "target_poi"]].itertuples(index=False, name=None)
    ) == [("A", "B"), ("M", "N")]
    assert transitions["source_joint_label"].tolist() == [("a",), ("m",)]


def test_r_next_is_one_for_context_determined_targets_and_zero_when_constant():
    deterministic = pd.DataFrame(
        {
            "target_poi": ["X", "X", "Y", "Y"],
            "source_joint_label": [("a",), ("a",), ("b",), ("b",)],
        }
    )
    assert compute_r_next(deterministic) == pytest.approx(1.0)

    constant = deterministic.assign(target_poi="X")
    assert compute_r_next(constant) == 0.0
    assert compute_r_next(deterministic.iloc[0:0]) == 0.0


def test_r_next_is_zero_for_identical_conditional_and_global_distributions():
    independent = pd.DataFrame(
        {
            "target_poi": ["X", "Y", "X", "Y"],
            "source_joint_label": [("a",), ("a",), ("b",), ("b",)],
        }
    )
    assert compute_r_next(independent) == pytest.approx(0.0, abs=1e-12)


def test_compute_ac_stig_end_to_end_and_diagnostics():
    checkins = _checkins(
        [
            (1, "t1", "A", "2024-01-01T00:00:00Z"),
            (1, "t1", "B", "2024-01-01T01:00:00Z"),
            (1, "t2", "A", "2024-01-02T00:00:00Z"),
            (1, "t2", "B", "2024-01-02T01:00:00Z"),
            (1, "t3", "A", "2024-01-03T00:00:00Z"),
            (1, "t3", "B", "2024-01-03T01:00:00Z"),
            (2, "t4", "C", "2024-01-04T00:00:00Z"),
        ]
    )
    context = pd.DataFrame(
        {
            "poi_id": ["A", "B", "C", "not-in-training"],
            "geo_label": ["g1", "g2", "g3", "g4"],
        }
    )
    result = compute_ac_stig(checkins, context, ["geo_label"])

    assert result["selected_features"] == ["geo_label"]
    assert result["n_users"] == 2
    assert result["n_pois"] == 3
    assert result["n_transitions"] == 3
    assert result["n_context_groups"] == 3
    assert result["singleton_group_ratio"] == 1.0
    assert result["median_pois_per_group"] == 1.0
    assert result["median_transitions_per_group"] == 3.0
    assert result["users_without_anchor_ratio"] == 0.5
    assert result["v_seq"] == pytest.approx(0.5)
    assert result["r_poi"] == pytest.approx(1.0)
    assert result["r_next"] == 0.0  # Every observed transition targets B.
    assert result["v_ctx"] == 0.0
    assert result["lambda_weight"] == pytest.approx(0.65)
    assert result["v_total"] == pytest.approx(0.325)

    sequence_only = compute_ac_stig(
        checkins, context, ["geo_label"], lambda_weight=1.0
    )
    assert sequence_only["v_total"] == pytest.approx(0.5)


@pytest.mark.parametrize("lambda_weight", [-0.1, 1.1, math.nan, math.inf])
def test_compute_ac_stig_rejects_invalid_lambda_weight(lambda_weight):
    checkins = _checkins(
        [(1, "t1", "A", "2024-01-01"), (1, "t1", "B", "2024-01-02")]
    )
    context = pd.DataFrame({"poi_id": ["A", "B"], "cat_label": [0, 1]})
    with pytest.raises(ValueError, match="lambda_weight"):
        compute_ac_stig(
            checkins, context, ["cat_label"], lambda_weight=lambda_weight
        )


def test_compute_ac_stig_rejects_missing_context_and_trajectory():
    checkins = _checkins(
        [(1, "t1", "A", "2024-01-01"), (1, "t1", "B", "2024-01-02")]
    )
    context = pd.DataFrame({"poi_id": ["A"], "cat_label": ["food"]})
    with pytest.raises(ValueError, match="missing 1 POI"):
        compute_ac_stig(checkins, context, ["cat_label"])

    checkins.loc[0, "trajectory_id"] = None
    with pytest.raises(ValueError, match="trajectory_id contains missing"):
        compute_anchor_sequence_value(checkins)


def test_empty_training_data_returns_zero_components():
    checkins = _checkins([])
    context = pd.DataFrame({"poi_id": [], "geo_label": []})
    result = compute_ac_stig(checkins, context, ["geo_label"])
    assert result["n_users"] == 0
    assert result["n_pois"] == 0
    assert result["n_transitions"] == 0
    assert result["v_total"] == 0.0
