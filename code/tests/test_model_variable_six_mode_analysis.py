import math

import pytest

from models import model_variable_six_mode_analysis as analysis


def _master_row():
    row = {
        "dataset_key": "p11_cycle",
        "patient_id": "p11",
        "cycle_id": "2026-05__Studies",
        "timepoint": "Day0",
        "planar_day": 0.0,
        "actual_frame_duration_s": 10.0,
        "qspect_activity_at_planar_time_mbq": 100.0,
        "dead_time_dtcf": 1.2,
        "energy_width_lower_scatter_kev": 10.0,
        "energy_width_photopeak_kev": 20.0,
        "energy_width_upper_scatter_kev": 10.0,
        "energy_width_low_energy_scatter_kev": 100.0,
    }
    # Densities for AP+PA: lower=2, photopeak=10, upper=3, general=30.
    base_counts = {
        "lower_scatter": 200.0,
        "photopeak": 2000.0,
        "upper_scatter": 300.0,
        "low_energy_scatter": 30000.0,
    }
    scales = {
        "ap_pa_counts": 1.0,
        "gm_counts": 0.4,
        "gm_global_counts": 0.45,
    }
    for support, support_scale in (("full", 1.0), ("crop", 0.5)):
        for window, value in base_counts.items():
            total = value * support_scale
            row[f"counts_{support}_{window}_ap_counts"] = total / 2.0
            row[f"counts_{support}_{window}_pa_counts"] = total / 2.0
            for count_name, combination_scale in scales.items():
                row[f"counts_{support}_{window}_{count_name}"] = (
                    total * combination_scale
                )
        for count_name, combination_scale in scales.items():
            row[f"counts_{support}_primary_tew_{count_name}"] = (
                1500.0 * support_scale * combination_scale
            )
    return row


def test_all_six_modes_reproduce_expected_model_ratios():
    rows = analysis.build_variable_rows(
        [_master_row()],
        {
            "p11_cycle": {
                "weight_over_height_kg_per_m": 40.0,
            }
        },
    )
    assert len(rows) == 6
    assert {
        (row["count_support"], row["count_combination"]) for row in rows
    } == {
        (support, combination)
        for support in ("full", "crop")
        for combination in ("ap_pa", "gm_pixel", "gm_global")
    }
    for row in rows:
        assert row["m1_general_over_photopeak_ratio"] == pytest.approx(3.0)
        assert row["m1_log_general_over_photopeak"] == pytest.approx(math.log(3.0))
        assert row["m4_adjacent_over_photopeak_ratio"] == pytest.approx(0.5)
        assert row["m5_tew_retained_fraction"] == pytest.approx(0.75)
        assert row["m6_photopeak_all_fraction"] == pytest.approx(10.0 / 45.0)
        assert row["m7_lower_over_photopeak_ratio"] == pytest.approx(0.2)
        assert row["m8_upper_over_photopeak_ratio"] == pytest.approx(0.3)
        assert row["m9_photopeak_over_general_ratio"] == pytest.approx(1.0 / 3.0)
        assert row["m9_log_photopeak_over_general"] == pytest.approx(-math.log(3.0))
        assert row["m2_photopeak_ap_pa_asymmetry"] == pytest.approx(0.0)
        assert row["m9_all_window_ap_pa_asymmetry"] == pytest.approx(0.0)
        assert row["weight_over_height_kg_per_m"] == pytest.approx(40.0)


def test_cycle_summary_uses_underlying_positive_ratio_for_cv():
    rows = []
    for day, ratio in enumerate((1.0, 2.0, 3.0)):
        row = analysis.build_variable_rows([_master_row()], {})[0]
        row["planar_day"] = float(day)
        row["m1_general_over_photopeak_ratio"] = ratio
        row["m1_log_general_over_photopeak"] = math.log(ratio)
        rows.append(row)
    summary = next(
        row
        for row in analysis.summarize_variables(rows)
        if row["variable_key"] == "M1"
    )
    assert summary["mean_underlying_ratio"] == pytest.approx(2.0)
    assert summary["cv_underlying_ratio_percent"] == pytest.approx(50.0)
