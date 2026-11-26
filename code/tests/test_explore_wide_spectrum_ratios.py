import math

import pytest

from corrections.dead_time import explore_wide_spectrum_ratios as analysis


def _master_row(dataset_key="p11_cycle"):
    row = {
        "dataset_key": dataset_key,
        "patient_id": "p11",
        "cycle_id": "2026-05__Studies",
        "timepoint": "Day0",
        "planar_day": 0.0,
        "actual_frame_duration_s": 10.0,
        "dead_time_dtcf": 1.25,
        "dead_time_loss_percent": 20.0,
        "wide_spectrum_mean_cps": 50.0,
    }
    counts = {
        "lower_scatter": 10.0,
        "photopeak": 40.0,
        "upper_scatter": 10.0,
        "low_energy_scatter": 140.0,
    }
    scales = {
        "ap_pa_counts": 1.0,
        "gm_counts": 0.4,
        "gm_global_counts": 0.45,
    }
    for support, support_scale in (("full", 1.0), ("crop", 0.5)):
        for count_name, combination_scale in scales.items():
            scale = support_scale * combination_scale
            for window, value in counts.items():
                row[f"counts_{support}_{window}_{count_name}"] = value * scale
            row[f"counts_{support}_primary_tew_{count_name}"] = 100.0 * scale
    return row


def test_ratio_calculation_covers_supports_and_detector_combinations():
    rows = analysis.build_ratio_rows(
        [_master_row()],
        {
            "p11_cycle": {
                "weight_kg": 80.0,
                "height_m": 2.0,
                "weight_over_height_kg_per_m": 40.0,
                "bmi_kg_per_m2": 20.0,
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
        assert row["wide_over_photopeak"] == pytest.approx(5.0)
        assert row["wide_over_primary"] == pytest.approx(2.0)
        assert row["lower_over_photopeak"] == pytest.approx(0.25)
        assert row["lower_over_general_scatter"] == pytest.approx(1.0 / 14.0)
        assert row["general_scatter_over_photopeak"] == pytest.approx(3.5)
        assert row["weight_over_height_kg_per_m"] == pytest.approx(40.0)


def test_dtcf_parser_is_conservative_and_does_not_read_fov_numbers():
    assert analysis.parse_dtcf_values("FOV 1 DTCF=1.125; FOV 2 DTCF: 1.08") == (
        1.125,
        1.08,
    )
    assert analysis.parse_dtcf_values("FOV 1, FOV 2, FOV 3") == ()
    assert analysis.parse_dtcf_values(None) == ()


def test_cycle_summary_reports_sample_cv():
    rows = []
    for day, value in enumerate((2.0, 4.0, 6.0)):
        row = next(
            candidate
            for candidate in analysis.build_ratio_rows([_master_row()], {})
            if candidate["count_support"] == "full"
            and candidate["count_combination"] == "ap_pa"
        )
        row["planar_day"] = float(day)
        row["wide_over_photopeak"] = value
        row["wide_over_primary"] = 2.0 * value
        row["lower_over_photopeak"] = 0.5 * value
        row["lower_over_general_scatter"] = 0.25 * value
        rows.append(row)
    summary = analysis.summarize_cycles(rows)[0]
    expected_cv = 100.0 * 2.0 / 4.0
    assert summary["cv_wide_over_photopeak_percent"] == pytest.approx(expected_cv)
    assert summary["cv_wide_over_primary_percent"] == pytest.approx(expected_cv)
    assert summary["cv_lower_over_photopeak_percent"] == pytest.approx(expected_cv)
    assert summary["cv_lower_over_general_scatter_percent"] == pytest.approx(
        expected_cv
    )
    assert math.isfinite(summary["maximum_planar_count_loss_percent"])


def test_body_association_uses_every_available_cycle():
    cycle_rows = []
    for patient, cycle, ratio, weight in (
        ("p11", "2026-05__Studies", 2.0, 70.0),
        ("p11", "2026-07__Studies", 4.0, 70.0),
        ("p8", "2026-06__Studies", 5.0, 90.0),
        ("p17", "2026-09__Studies", 7.0, 110.0),
    ):
        cycle_rows.append(
            {
                "dataset_key": f"{patient}_{cycle}",
                "patient_id": patient,
                "cycle_id": cycle,
                "count_support": "full",
                "count_support_label": "Image complète",
                "count_combination": "gm_global",
                "count_combination_label": "GM globale",
                "mean_wide_over_photopeak": ratio,
                "mean_wide_over_primary": ratio + 1.0,
                "mean_lower_over_photopeak": ratio / 10.0,
                "mean_lower_over_general_scatter": ratio / 20.0,
                "mean_general_scatter_over_photopeak": ratio / 4.0,
                "weight_kg": weight,
                "height_m": 2.0,
                "weight_over_height_kg_per_m": weight / 2.0,
                "bmi_kg_per_m2": weight / 4.0,
            }
        )

    patients = analysis.summarize_patients(cycle_rows)
    p11 = next(row for row in patients if row["patient_id"] == "p11")
    assert len(patients) == 3
    assert p11["number_of_cycles"] == 2
    assert p11["mean_wide_over_photopeak"] == pytest.approx(3.0)

    associations = analysis.build_body_association_rows(cycle_rows)
    selected = next(
        row
        for row in associations
        if row["ratio_field"] == "mean_wide_over_photopeak"
        and row["body_index"] == "weight_over_height_kg_per_m"
        and row["count_support"] == "full"
        and row["count_combination"] == "gm_global"
    )
    assert selected["number_of_cycles"] == 4
    assert selected["number_of_patients"] == 3
    assert math.isfinite(selected["pearson_r"])
