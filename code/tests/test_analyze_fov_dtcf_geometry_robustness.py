from types import SimpleNamespace

import numpy as np
import pytest

from corrections.dead_time import analyze_fov_dtcf_geometry_robustness as audit


def _mapped(index, top, bottom, uid="uid"):
    return {
        "row_top": top,
        "row_bottom": bottom,
        "row_top_float": float(top),
        "row_bottom_float": float(bottom),
        "raw_union_length_mm": 300.0,
        "fov": SimpleNamespace(
            scan_index=index,
            longitudinal_dimension_mm=120.0,
            frame_of_reference_uid=uid,
        ),
    }


def test_overlap_strategy_uses_minimum_mean_or_maximum_only_in_overlap():
    mapped = [_mapped(1, 0, 4), _mapped(2, 3, 7), _mapped(3, 6, 10)]
    minimum = audit.overlap_strategy_row_map(
        mapped, (1.1, 1.2, 1.3), 10, 0, 10, "minimum"
    )
    mean = audit.overlap_strategy_row_map(
        mapped, (1.1, 1.2, 1.3), 10, 0, 10, "mean"
    )
    maximum = audit.overlap_strategy_row_map(
        mapped, (1.1, 1.2, 1.3), 10, 0, 10, "maximum"
    )
    assert minimum[3] == pytest.approx(1.1)
    assert mean[3] == pytest.approx(1.15)
    assert maximum[3] == pytest.approx(1.2)
    assert minimum[5] == mean[5] == maximum[5] == pytest.approx(1.2)


def test_linear_overlap_strategy_blends_superior_to_inferior_fov():
    mapped = [_mapped(1, 0, 6), _mapped(2, 3, 9), _mapped(3, 8, 12)]
    gradual = audit.overlap_strategy_row_map(
        mapped, (1.1, 1.2, 1.3), 12, 0, 12, "linear_transition"
    )
    assert gradual[0:3].tolist() == pytest.approx([1.1, 1.1, 1.1])
    assert gradual[3:6].tolist() == pytest.approx([1.1, 1.15, 1.2])
    assert gradual[6:8].tolist() == pytest.approx([1.2, 1.2])
    assert gradual[8] == pytest.approx(1.25)
    assert gradual[9:12].tolist() == pytest.approx([1.3, 1.3, 1.3])


def test_shifted_row_map_uses_edge_padding_and_never_wraps():
    factors = np.asarray([np.nan, 1.0, 1.1, 1.2, 1.3, np.nan])
    positive = audit.shifted_row_map(factors, 1, 5, 1)
    negative = audit.shifted_row_map(factors, 1, 5, -1)
    assert positive[1:5].tolist() == pytest.approx([1.0, 1.0, 1.1, 1.2])
    assert negative[1:5].tolist() == pytest.approx([1.1, 1.2, 1.3, 1.3])
    assert np.isnan(positive[0]) and np.isnan(positive[-1])


def test_geometry_metrics_detects_complete_ordered_overlap_without_gap():
    mapped = [_mapped(1, 0, 4), _mapped(2, 3, 7), _mapped(3, 6, 10)]
    coverage = np.asarray([1, 1, 1, 2, 1, 1, 2, 1, 1, 1])
    row = {
        "crop_top": 0,
        "crop_bottom": 10,
        "coverage_count": coverage,
        "mapped_fovs": mapped,
    }
    metrics = audit.geometry_metrics(row)
    assert metrics["gap_rows"] == 0
    assert metrics["overlap_rows"] == 2
    assert metrics["overlap_percent"] == pytest.approx(20.0)
    assert metrics["scan_order_valid"] is True
    assert metrics["frame_of_reference_consistent"] is True


def test_robustness_reference_matches_exact_effective_dtcf():
    mapped = [_mapped(1, 0, 4), _mapped(2, 3, 7), _mapped(3, 6, 10)]
    baseline = audit.overlap_strategy_row_map(
        mapped, (1.1, 1.2, 1.3), 10, 0, 10, "mean"
    )
    timepoint = {
        "planar_image": np.ones((10, 2), dtype=float),
        "crop_top": 0,
        "crop_bottom": 10,
        "row_factors": baseline,
        "mapped_fovs": mapped,
        "dtcf_values": (1.1, 1.2, 1.3),
    }
    rows = audit.robustness_rows(timepoint)
    reference = next(row for row in rows if row["variant_family"] == "reference")
    gradual = next(
        row
        for row in rows
        if row["variant"] == "linear transition across overlaps"
    )
    assert reference["relative_corrected_count_change_percent"] == pytest.approx(0.0)
    assert reference["effective_dtcf"] == pytest.approx(np.mean(baseline))
    assert np.isfinite(gradual["effective_dtcf"])

