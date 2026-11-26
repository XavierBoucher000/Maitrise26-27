import pytest

from models import patient_sensitivity_dead_time_comparison as comparison


def _row(day: int, activity: float, ap: float, pa: float, dtcf: float) -> dict:
    return {
        "dataset_key": "p11_2026_05_studies",
        "patient_id": "p11",
        "cycle_id": "2026-05__Studies",
        "dataset_label": "P11 2026-05",
        "timepoint": f"J{day}",
        "planar_day": day,
        "reference_activity_mbq": activity,
        "actual_frame_duration_s": 100.0,
        "counts_full_photopeak_ap_counts": ap,
        "counts_full_photopeak_pa_counts": pa,
        "counts_crop_photopeak_ap_counts": ap / 2.0,
        "counts_crop_photopeak_pa_counts": pa / 2.0,
        "dead_time_dtcf": dtcf,
        "dead_time_loss_percent": 100.0 * (1.0 - 1.0 / dtcf),
    }


def test_photopeak_rate_changes_only_by_dtcf():
    row = _row(0, 7000.0, 40000.0, 22500.0, 1.12)
    observed = comparison.photopeak_global_gm_rate(
        row, count_support="full", apply_dead_time=False
    )
    corrected = comparison.photopeak_global_gm_rate(
        row, count_support="full", apply_dead_time=True
    )
    assert observed == pytest.approx(300.0)
    assert corrected / observed == pytest.approx(1.12)


def test_build_comparison_rows_is_paired():
    rows = [
        _row(0, 7000.0, 490000.0, 490000.0, 1.12),
        _row(1, 5000.0, 360000.0, 360000.0, 1.06),
        _row(2, 3000.0, 230000.0, 230000.0, 1.02),
    ]
    metrics, points = comparison.build_comparison_rows(
        rows, count_support="full"
    )
    assert {row["scenario"] for row in metrics} == {
        "without_dead_time",
        "with_dead_time",
    }
    assert len(metrics) == 2
    assert len(points) == 6
    for day in range(3):
        paired = [row for row in points if int(row["planar_day"]) == day]
        assert len(paired) == 2
        ratio = paired[1]["analysis_rate_cps"] / paired[0]["analysis_rate_cps"]
        assert ratio == pytest.approx(rows[day]["dead_time_dtcf"])
