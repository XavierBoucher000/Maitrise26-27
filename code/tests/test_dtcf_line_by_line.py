from pathlib import Path

import numpy as np

from corrections.dead_time import dead_time
from corrections.dead_time import dtcf_line_by_line as linewise


def _mapped(index: int, top: int, bottom: int) -> dict:
    return {
        "row_top": top,
        "row_bottom": bottom,
        "row_top_float": float(top),
        "row_bottom_float": float(bottom),
        "fov": type("FOV", (), {"scan_index": index})(),
    }


def test_equivalent_rate_round_trip():
    target = 1.052
    rate = linewise.equivalent_rwo_from_dtcf(target, 0.632)
    recovered, _warnings = dead_time.dead_time_correction_factor(rate, 0.632)
    assert np.isclose(recovered, target, rtol=1e-10)


def test_uniform_profile_and_targets_return_constant_factor():
    profile = np.ones(12, dtype=float)
    primary = np.ones((12, 2), dtype=float)
    mapped = [_mapped(1, 0, 5), _mapped(2, 4, 9), _mapped(3, 8, 12)]
    targets = (1.03, 1.03, 1.03)
    result = linewise.fit_linewise_dtcf_profile(
        profile, primary, mapped, targets, 0, 12
    )
    assert result["optimizer_success"]
    assert np.allclose(result["line_factors"], 1.03, atol=1e-7)
    assert np.max(np.abs(result["relative_residual_percent_by_fov"])) < 1e-5


def test_variable_profile_matches_regional_targets_after_overlap_blending():
    profile = np.asarray(
        [1.0, 1.3, 1.8, 2.4, 2.0, 1.5, 1.1, 0.8, 1.0, 1.4, 1.9, 2.2]
    )
    primary = np.column_stack((profile * 4.0, profile * 2.0))
    mapped = [_mapped(1, 0, 5), _mapped(2, 4, 9), _mapped(3, 8, 12)]
    targets = (1.02, 1.05, 1.03)
    result = linewise.fit_linewise_dtcf_profile(
        profile, primary, mapped, targets, 0, 12
    )
    assert result["optimizer_success"]
    assert float(np.ptp(result["line_factors"])) > 0.005
    assert np.max(np.abs(result["relative_residual_percent_by_fov"])) < 1e-4


def test_wide_profile_uses_arithmetic_mean_of_ap_pa_four_windows():
    images = []
    energies = ["Low Energy Scatter", "Lower Scatter", "Photopeak", "Upper Scatter"]
    for energy_index, energy in enumerate(energies, start=1):
        for view, multiplier in (("AP", 1.0), ("PA", 3.0)):
            image = np.full((3, 2), energy_index * multiplier, dtype=float)
            images.append(
                {
                    "energy_window": energy,
                    "view": view,
                    "image": image,
                }
            )
    profile = linewise.wide_spectrum_row_profile(
        images, smoothing_sigma_rows=0.0
    )
    # Sum energies=10 per pixel for AP and 30 for PA; mean=20; 2 columns=40.
    assert np.allclose(profile, 40.0)


def test_simple_validation_separates_weighted_mean_baseline_and_hotspot():
    profile = np.asarray(
        [1.0, 1.2, 1.6, 2.0, 1.8, 1.4, 1.0, 0.8, 1.0, 1.5, 2.0, 2.4]
    )
    primary = np.column_stack((profile * 4.0, profile * 2.0))
    mapped = [_mapped(1, 0, 5), _mapped(2, 4, 9), _mapped(3, 8, 12)]
    targets = (1.02, 1.05, 1.03)
    fit = linewise.fit_linewise_dtcf_profile(
        profile, primary, mapped, targets, 0, 12
    )
    timepoint = {
        "label": "Day0",
        "study_date": "20260101",
        "line_factors": fit["line_factors"],
        "wide_profile": profile,
        "planar_image": primary,
        "mapped_fovs": mapped,
        "dtcf_values": targets,
    }
    fov_rows, hotspot_rows = linewise.simple_linewise_validation_rows(
        [timepoint]
    )
    assert len(fov_rows) == 3
    assert len(hotspot_rows) == 1
    for row, target in zip(fov_rows, targets):
        assert np.isclose(
            row["primary_count_weighted_mean_line_dtcf"], target, atol=1e-7
        )
    central = fov_rows[1]
    assert central["hotspot_mean_line_dtcf"] > central["target_dtcf"]
