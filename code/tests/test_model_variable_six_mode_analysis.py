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
        "local_dwell_time_s": 2.0,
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


def test_wide_primary_uses_raw_window_totals_and_tew_primary():
    rows = analysis.build_variable_rows([_master_row()], {})
    assert rows[0]["log_wide_over_primary"] == pytest.approx(
        math.log((200.0 + 2000.0 + 300.0 + 30000.0) / 1500.0)
    )
    assert rows[0]["log_lower_over_general"] == pytest.approx(math.log(2.0 / 30.0))
    assert rows[0]["log_photopeak_gm_overlap"] == pytest.approx(math.log(0.4 / 0.45))
    assert rows[0]["lower_general_view_asymmetry"] == pytest.approx(0.0)


def test_crop_validation_holds_out_all_patient_cycles_and_uses_local_dwell():
    masters = []
    for patient, month, activity in (
        ("p11", "05", 100.0), ("p11", "07", 80.0), ("p8", "06", 120.0), ("p17", "09", 180.0),
    ):
        row = _master_row()
        row.update(
            patient_id=patient, cycle_id=f"2026-{month}__Studies",
            dataset_key=f"{patient}_{month}", qspect_activity_at_planar_time_mbq=activity,
        )
        masters.append(row)
    models = {"M0": analysis.CROP_MODELS["M0"]}
    metrics, predictions = analysis.evaluate_crop_holdout(analysis.build_variable_rows(masters, {}), models)
    assert len(metrics) == 6 * 3
    assert len(predictions) == 6 * 4
    held = [
        row for row in predictions
        if row["patient_id"] == "p11" and row["rate_mode"] == "raw" and row["combination"] == "gm_pixel"
    ]
    assert len(held) == 2
    rate = (2000.0 * 0.5 * 0.4) / 2.0 * 1.2
    sensitivity = (rate / 120.0 + rate / 180.0) / 2.0
    for item in held:
        assert item["n_train"] == item["n_test"] == 2
        assert item["planar_rate_cps"] == pytest.approx(rate)
        assert item["predicted_activity_mbq"] == pytest.approx(rate / sensitivity)
    key = ("M0", "gm_pixel", "raw")
    match = [row["mare_percent"] for row in metrics if (row["model"], row["combination"], row["rate_mode"]) == key]
    assert analysis._macro_mare(metrics)[key] == pytest.approx(sum(match) / 3)


def test_crop_validation_rejects_unpaired_modes():
    rows = analysis.build_variable_rows([_master_row()], {})
    rows = [row for row in rows if row["count_combination"] != "gm_global"]
    with pytest.raises(ValueError, match="same unique acquisitions"):
        analysis.evaluate_crop_holdout(rows)


def test_crop_mare_matrices_use_the_same_model_order_and_keep_missing_values():
    macro = {
        ("M7", "gm_pixel", "raw"): 35.6,
        ("M7", "gm_pixel", "tew"): 34.2,
        ("M7", "ap_pa", "tew"): 11.0,
    }
    raw_models, raw = analysis._crop_mare_matrix(macro, "raw")
    tew_models, tew = analysis._crop_mare_matrix(macro, "tew")
    assert raw_models == tew_models
    assert len(set(raw_models)) == len(raw_models) == len(analysis.CROP_MODELS)
    assert set(raw_models) == analysis.CROP_MODELS.keys()
    row = raw_models.index("M7")
    assert raw[row, 0] == 35.6
    assert tew[row, 0] == 34.2
    assert tew[row, 2] == 11.0
    assert math.isnan(raw[row, 2])


def test_temporal_figures_cover_all_components_of_the_validation_predictors():
    historical = {spec["value_field"] for spec in analysis.VARIABLE_SPECS}
    added = {spec["value_field"] for spec in analysis.COMPLEMENTARY_TIME_SPECS}
    predictors = {field for _, fields in analysis.CROP_MODELS.values() for field in fields}
    assert added == predictors - historical
    rows = analysis.build_variable_rows([_master_row()], {})
    assert added <= rows[0].keys()


def test_wide_primary_temporal_figure_displays_ratios_not_logs(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis, "_save", lambda figure, path: figure)
    rows = analysis.build_variable_rows([_master_row()], {})
    spec = next(item for item in analysis.COMPLEMENTARY_TIME_SPECS if item["key"] == "wide_primary")
    figure = analysis.plot_variable_vs_time(rows, spec, tmp_path / "unused.png")
    try:
        assert len(figure.axes) == 6
        for axis in figure.axes:
            assert axis.lines[0].get_ydata()[0] == pytest.approx(
                (200.0 + 2000.0 + 300.0 + 30000.0) / 1500.0
            )
            assert axis.get_ylim() == figure.axes[0].get_ylim()
    finally:
        analysis.plt.close(figure)
