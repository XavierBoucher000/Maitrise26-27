import numpy as np
import pytest

from corrections.dead_time.compare_hotspot_line_pixel import (
    compare_ctac_activity, compare_factors, compare_hot_scope, gains_vs_no_dtcf,
)


def test_local_changes_can_cancel_in_total_without_counting_overlap_twice():
    primary = np.asarray([[5, 5], [10, 20], [1000, 1000]], dtype=float)
    coverage = np.asarray([1, 2, 0])
    line = np.asarray([1.10, 1.05, np.nan])
    reference = np.asarray([1.10, 1.10, np.nan])
    pixel = np.asarray([[1.10, 1.10], [1.09, 1.03], [np.nan, np.nan]])

    metrics = compare_factors(primary, coverage, reference, line, pixel)
    assert metrics["observed_counts"] == 40
    assert metrics["counts_overlap"] == 30
    assert metrics["gain_siemens_pct"] == pytest.approx(10.0)
    assert metrics["gain_line_pct"] == pytest.approx(6.25)
    assert metrics["gain_pixel_pct"] == pytest.approx(6.25)
    assert metrics["net_pixel_minus_line_pp"] == pytest.approx(0.0)
    assert metrics["net_from_overlap_pp"] == pytest.approx(0.0)
    assert metrics["local_abs_difference_pp"] == pytest.approx(2.0)


def test_invalid_coverage_is_not_silently_intersected():
    with pytest.raises(ValueError, match="same union"):
        compare_factors(
            np.ones((2, 1)), np.asarray([1, 0]), np.asarray([1.05, np.nan]),
            np.asarray([1.05, np.nan]), np.asarray([[1.05], [1.00]]),
        )


def test_ctac_weights_break_the_line_pixel_equal_total():
    counts = np.array([[100.0, 100.0], [500.0, 500.0]])
    coverage = np.array([1, 0])
    line = np.array([1.10, np.nan])
    pixel = np.array([[1.20, 1.00], [np.nan, np.nan]])
    uniform = compare_ctac_activity(counts, coverage, line, pixel, np.ones_like(counts))
    weighted = compare_ctac_activity(
        counts, coverage, line, pixel, np.array([[3.0, 1.0], [100.0, 100.0]]),
    )
    assert uniform["pixel_vs_line_ctac_percent"] == pytest.approx(0.0)
    assert weighted["line_counts"] == pytest.approx(220.0)
    assert weighted["pixel_counts"] == pytest.approx(220.0)
    assert weighted["line_ctac_counts"] == pytest.approx(440.0)
    assert weighted["pixel_ctac_counts"] == pytest.approx(460.0)
    assert weighted["pixel_vs_line_no_ctac_percent"] == pytest.approx(0.0)
    assert weighted["pixel_vs_line_ctac_percent"] == pytest.approx(100.0 * 20.0 / 440.0)
    line_gain = gains_vs_no_dtcf(weighted, "line", 10.0)
    pixel_gain = gains_vs_no_dtcf(weighted, "pixel", 10.0)
    assert line_gain["count_increase_percent"] == pytest.approx(10.0)
    assert pixel_gain["count_increase_percent"] == pytest.approx(10.0)
    assert line_gain["ctac_activity_increase_percent"] == pytest.approx(10.0)
    assert pixel_gain["ctac_activity_increase_percent"] == pytest.approx(15.0)
    assert pixel_gain["dtcf_share_of_final_activity_percent"] == pytest.approx(100.0 * 60.0 / 460.0)


def test_hot_scope_counts_spillover_and_uses_same_pixels_for_both_gains():
    stats = compare_hot_scope(
        np.asarray([[3, 9], [7, 5], [1000, 1000]], dtype=float),
        np.asarray([[True, True], [True, True], [False, False]]),
        np.asarray([True, False, True]),
        np.asarray([[True, False], [True, False], [True, True]]),
        np.asarray([1.10, 1.05, np.nan]),
        np.asarray([[1.20, 1.02], [1.10, 1.01], [np.nan, np.nan]]),
    )
    assert stats["hot_line_counts_outside_pixel_mask_pct"] == pytest.approx(75)
    assert stats["gain_line_in_hot_pixels_pct"] == pytest.approx(6.5)
    assert stats["gain_pixel_in_hot_pixels_pct"] == pytest.approx(13)
    assert stats["delta_in_hot_pixels_pp"] == pytest.approx(6.5)
    assert stats["delta_outside_hot_pixels_pp"] == pytest.approx(-46 / 7)
