import numpy as np
import pytest

from corrections.dead_time import dtcf_two_zone_hotspot as two_zone


def _mapped(index: int, top: int, bottom: int) -> dict:
    return {
        "row_top": top,
        "row_bottom": bottom,
        "row_top_float": float(top),
        "row_bottom_float": float(bottom),
        "fov": type("FOV", (), {"scan_index": index})(),
    }


def test_pixel_peaks_do_not_join_across_flattened_row_boundary():
    image = np.zeros((7, 4))
    image[1:4, -1] = (8, 3, 2)
    image[4:6, 0] = (2, 8)
    fovs = [_mapped(1, 0, 5), _mapped(2, 3, 7)]
    owners = two_zone._pixel_overlap_owners(image, image > 0, fovs)
    assert owners[3, -1] == 0
    assert owners[4, 0] == 1
    assert owners[3, 0] == -1


def test_exact_unity_fov_takes_precedence_over_a_hot_overlap_owner():
    mapped = [_mapped(1, 0, 3), _mapped(2, 2, 6), _mapped(3, 5, 8)]
    fit = two_zone._calibrate_centered_profile_to_fovs(
        np.linspace(0.0, 1.0, 8), np.ones(8), mapped,
        (1.0, 1.001, 1.0), 0.002,
        overlap_owner=np.array([-1, -1, 1, -1, -1, 1, -1, -1]),
    )
    assert np.all(fit["factors"][[0, 1, 2, 5, 6, 7]] == 1.0)
    assert np.allclose(fit["weighted_means"], (1.0, 1.001, 1.0), atol=1e-10, rtol=0)
    assert fit["physical_solution"]


def test_pixel_models_share_fov_targets_and_keep_transverse_contrast():
    image = np.arange(1.0, 121.0).reshape(12, 10)
    image[5:8, 3:5] *= 5
    image[9, 0] *= 6
    primary = np.sqrt(image)
    fovs = [_mapped(1, 1, 5), _mapped(2, 4, 9), _mapped(3, 8, 11)]
    targets = (1.03, 1.09, 1.04)
    row = two_zone.as_pixel_timepoint({
        "label": "J0",
        "wide_spectrum_image": image,
        "planar_image": primary,
        "mapped_fovs": fovs,
        "full_fov_targets": targets,
        "full_fov_step_factors": np.ones(12),
        "full_binary_requested_amplitude": 0.025,
        "full_continuous_requested_amplitude": 0.04,
    })
    peak = two_zone.fit_peak_junction(row)
    floor = two_zone.fit_floor_from_cold_outer_fovs(row, peak)
    assert row["full_hotspot_mask"].sum() == 12
    assert floor["source_scans"] == [1]
    for array in (peak["factors"], floor["factors"], row["full_continuous_factors"]):
        factors = array.reshape(image.shape)
        assert np.isnan(factors[[0, 11]]).all()
        assert np.nanmin(array) >= 1 - 1e-7
        assert np.ptp(factors[6]) > 0
        for fov, target in zip(fovs, targets):
            s = slice(fov["row_top"], fov["row_bottom"])
            assert np.average(factors[s], weights=primary[s]) == pytest.approx(target, abs=1e-9)


def test_two_zone_solution_reconstructs_central_target():
    profile = np.asarray([1, 1, 1, 1, 1, 2, 3, 4, 10, 5, 1, 1], dtype=float)
    primary_rows = np.asarray([2, 2, 2, 2, 2, 1, 1, 1, 8, 2, 2, 2], dtype=float)
    primary = np.column_stack((primary_rows * 0.5, primary_rows * 0.5))
    mapped = [_mapped(1, 0, 4), _mapped(2, 4, 10), _mapped(3, 9, 12)]
    result = two_zone.estimate_two_zone_dtcf(
        profile,
        primary,
        mapped,
        (1.02, 1.05, 1.04),
        hotspot_quantile=0.80,
    )
    assert np.isclose(result["reconstructed_central_dtcf"], 1.05)
    assert abs(result["reconstruction_residual"]) < 1e-12
    assert result["hotspot_dtcf"] > result["central_target_dtcf"]
    assert result["central_target_dtcf"] > result["baseline_dtcf"]
    assert result["physical_solution"]
    assert np.isclose(result["soft_reconstructed_central_dtcf"], 1.05)
    assert abs(result["soft_reconstruction_residual"]) < 1e-12
    assert result["soft_physical_solution"]
    assert result["soft_minimum_dtcf"] >= result["baseline_dtcf"]
    assert np.unique(np.round(result["soft_factors"], 10)).size > 2


def test_baseline_is_outer_fov_count_weighted_mean():
    profile = np.asarray([1, 1, 1, 1, 6, 1, 1, 1], dtype=float)
    primary_rows = np.asarray([3, 3, 1, 1, 6, 1, 1, 1], dtype=float)
    primary = np.column_stack((primary_rows, np.zeros_like(primary_rows)))
    mapped = [_mapped(1, 0, 2), _mapped(2, 2, 6), _mapped(3, 6, 8)]
    result = two_zone.estimate_two_zone_dtcf(
        profile,
        primary,
        mapped,
        (1.01, 1.04, 1.03),
        hotspot_quantile=0.75,
    )
    expected = np.average((1.01, 1.03), weights=(6.0, 2.0))
    assert np.isclose(result["baseline_dtcf"], expected)


def test_two_zone_model_rejects_zero_count_hotspot():
    profile = np.asarray([1, 1, 1, 8, 1, 1], dtype=float)
    primary = np.ones((6, 1), dtype=float)
    primary[3] = 0.0
    mapped = [_mapped(1, 0, 2), _mapped(2, 2, 5), _mapped(3, 4, 6)]
    try:
        two_zone.estimate_two_zone_dtcf(
            profile,
            primary,
            mapped,
            (1.01, 1.03, 1.01),
            hotspot_quantile=0.80,
        )
    except ValueError as error:
        assert "hotspot" in str(error).lower()
    else:
        raise AssertionError("Expected a zero-count hotspot to be rejected")


def test_hot_zone_percentile_bands_are_nested_rank_bands():
    image = np.arange(1.0, 101.0).reshape(10, 10)
    labels = two_zone.hot_zone_percentile_bands(
        image,
        0,
        10,
        cumulative_percentages=(10.0, 15.0, 20.0, 25.0),
        support_threshold_fraction=0.0,
    )
    assert np.sum(labels == 4) == 10
    assert np.sum(labels == 3) == 5
    assert np.sum(labels == 2) == 5
    assert np.sum(labels == 1) == 5
    assert np.all(labels.ravel()[-10:] == 4)


def test_full_fov_profiles_reproduce_each_fov_target():
    row_profile = np.asarray(
        [1, 1, 2, 3, 4, 8, 12, 5, 3, 7, 2, 1], dtype=float
    )
    wide_image = np.repeat(row_profile[:, None], 4, axis=1)
    primary_rows = np.asarray(
        [2, 3, 4, 5, 8, 10, 12, 9, 6, 5, 3, 2], dtype=float
    )
    primary_image = np.repeat((primary_rows / 4.0)[:, None], 4, axis=1)
    mapped = [_mapped(1, 0, 5), _mapped(2, 4, 9), _mapped(3, 8, 12)]
    targets = np.asarray([1.02, 1.06, 1.03], dtype=float)
    result = two_zone.estimate_full_fov_hotspot_profiles(
        row_profile,
        wide_image,
        primary_image,
        mapped,
        targets,
        binary_amplitude=0.035,
        continuous_amplitude=0.025,
        hotspot_quantile=0.80,
    )
    assert np.allclose(result["full_binary_fov_means"], targets, atol=1e-12)
    assert np.allclose(
        result["full_continuous_fov_means"], targets, atol=1e-12
    )
    assert np.max(np.abs(result["full_binary_residuals"])) < 1e-12
    assert np.max(np.abs(result["full_continuous_residuals"])) < 1e-12
    assert result["full_binary_physical_solution"]
    assert result["full_continuous_physical_solution"]
    assert np.unique(result["full_fov_coverage"]).size > 1


def test_required_hotspot_dtcf_preserves_weighted_mean():
    baselines = np.asarray([1.0, 1.005, 1.01])
    hotspot = two_zone.required_hotspot_dtcf(
        1.04,
        hot_counts=20.0,
        non_hot_counts=80.0,
        non_hot_dtcf=baselines,
    )
    reconstructed = (20.0 * hotspot + 80.0 * baselines) / 100.0
    assert np.allclose(reconstructed, 1.04)
    assert np.all(np.diff(hotspot) < 0.0)


def test_sensitivity_curves_stop_at_each_fov_equality_point():
    row = {
        **_outer_floor_example(lower_target=1.024),
        "label": "Day0",
        "study_date": "20260915",
    }
    row["full_fov_targets"][1] = 1.043
    result = {"patient_id": "test", "cycle_id": "test", "timepoints": [row]}
    rows = two_zone.hotspot_baseline_sensitivity_rows(result, samples=5)
    assert {sample["fov_index"] for sample in rows} == {2, 3}
    for i, target in ((2, 1.043), (3, 1.024)):
        curve = [sample for sample in rows if sample["fov_index"] == i]
        x = np.asarray([sample["imposed_non_hot_dtcf"] for sample in curve])
        y = np.asarray([sample["required_hot_dtcf"] for sample in curve])
        assert x[0] == 1.0
        assert x[-1] == y[-1] == target
        assert np.all(y[:-1] > x[:-1])
        hot_fraction = curve[0]["hot_count_fraction"]
        np.testing.assert_allclose(hot_fraction * y + (1 - hot_fraction) * x, target)


def _outer_floor_example(lower_target=1.03):
    hot = np.zeros(16, dtype=bool)
    hot[[7, 8, 10, 11]] = True
    return {
        "planar_image": np.ones((16, 1)),
        "full_hotspot_mask": hot,
        "full_binary_factors": np.where(hot, 1.07, 1.02),
        "mapped_fovs": [_mapped(1, 1, 6), _mapped(2, 5, 11), _mapped(3, 10, 15)],
        "full_fov_targets": np.array([1.02, 1.05, lower_target]),
    }


def test_outer_floor_uses_non_hot_primary_counts_and_balances_overlaps():
    row = _outer_floor_example()
    result = two_zone.fit_two_zone_outer_floor(row)
    factors = result["factors"]
    np.testing.assert_allclose(result["outer_hot_fractions"], [0.0, 0.4])
    np.testing.assert_allclose(result["outer_non_hot_gains"], [0.02, 0.018])
    assert np.isclose(result["central_floor"], 1.019)
    assert np.isclose(factors[5], 1.019)  # Cold overlap uses the central floor.
    assert np.isclose(factors[10], 1.081)  # Hot overlap uses the central factor.
    np.testing.assert_allclose(result["fov_means"], row["full_fov_targets"])
    assert np.all(np.isnan(factors[[0, 15]]))
    assert np.nanmin(factors) >= 1.0


def test_outer_floor_reports_incompatible_overlap_budget():
    with pytest.raises(ValueError, match="chevauchement trop forte"):
        two_zone.fit_two_zone_outer_floor(_outer_floor_example(lower_target=1.005))


def test_peak_junction_uses_peak_fov_for_hot_overlap_only():
    row = _outer_floor_example()
    row["wide_profile"] = np.arange(16, dtype=float)
    row["full_binary_requested_amplitude"] = 0.035
    fit = two_zone.fit_peak_junction(row)
    assert fit["overlap_owner"][5] == -1  # Cold overlap stays 50/50.
    assert fit["overlap_owner"][10] == 2  # Peak at 11 in FOV 3.
    assert np.count_nonzero(fit["overlap_owner"] >= 0) == 1
    factors = fit["factors"]
    assert np.isclose(factors[10], factors[11])
    assert np.isclose(factors[5], (fit["offsets"][0] + fit["offsets"][1]) / 2)
    np.testing.assert_allclose(fit["weighted_means"], row["full_fov_targets"])
    assert fit["physical_solution"]


def test_cold_outer_floor_excludes_hot_source_and_preserves_fov_means():
    row = {
        "planar_image": np.ones((12, 1)),
        "wide_profile": np.arange(12, dtype=float),
        "full_hotspot_mask": np.isin(np.arange(12), [6, 7, 10, 11]),
        "mapped_fovs": [_mapped(1, 0, 4), _mapped(2, 4, 8), _mapped(3, 8, 12)],
        "full_fov_targets": np.array([1.03, 1.04, 1.02]),
        "full_binary_requested_amplitude": 0.035,
    }
    result = two_zone.fit_floor_from_cold_outer_fovs(row)
    assert result["source_scans"] == [1]
    assert result["floor"] == 1.03
    assert result["bounded_scans"] == [2]
    assert result["skipped_scans"] == {3: "cible Siemens sous le plancher"}
    factors = result["factors"]
    np.testing.assert_allclose(factors[4:8], [1.03, 1.03, 1.05, 1.05])
    np.testing.assert_allclose(
        two_zone._profile_fov_means({**row, "full_binary_factors": factors}),
        row["full_fov_targets"],
    )
    row["full_hotspot_mask"][0] = True
    no_sources = two_zone.fit_floor_from_cold_outer_fovs(row)
    assert no_sources["floor"] is None
    np.testing.assert_allclose(no_sources["factors"], two_zone.fit_peak_junction(row)["factors"])
