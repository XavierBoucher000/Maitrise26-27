import pytest

from corrections.dead_time import compare_fov_dtcf_impact as comparison


def _row(day: int, activity: float, crop_counts: float, full_counts: float) -> dict:
    return {
        "patient_id": "p8",
        "cycle_id": "2026-06__Studies",
        "timepoint": f"Day{day}",
        "planar_day": float(day),
        "reference_activity_mbq": activity,
        "actual_frame_duration_s": 100.0,
        "counts_crop_primary_tew_gm_counts": crop_counts,
        "counts_full_primary_tew_gm_counts": full_counts,
    }


def _correction(day: int, observed: float, factor: float) -> tuple:
    return (
        ("p8", "2026-06__Studies", f"Day{day}"),
        {
            "crop_observed_primary_counts": observed,
            "crop_corrected_primary_counts": observed * factor,
            "crop_effective_dtcf": factor,
            "crop_count_increase_percent": 100.0 * (factor - 1.0),
        },
    )


def test_full_support_changes_only_by_crop_count_gain():
    rows = [_row(0, 7000.0, 400.0, 500.0)]
    corrections = dict([_correction(0, 400.0, 1.05)])
    joined = comparison.add_fov_correction_factors(
        rows, corrections, support="full"
    )
    assert joined[0]["observed_primary_counts"] == pytest.approx(500.0)
    assert joined[0]["corrected_primary_counts"] == pytest.approx(520.0)
    assert joined[0]["effective_fov_dtcf"] == pytest.approx(1.04)


def test_paired_fit_uses_identical_points_and_only_changes_rate_by_dtcf():
    rows = [
        _row(0, 7000.0, 700000.0, 800000.0),
        _row(1, 5000.0, 500000.0, 580000.0),
        _row(2, 3000.0, 300000.0, 360000.0),
    ]
    corrections = dict(
        [
            _correction(0, 700000.0, 1.04),
            _correction(1, 500000.0, 1.02),
            _correction(2, 300000.0, 1.01),
        ]
    )
    joined = comparison.add_fov_correction_factors(
        rows, corrections, support="crop"
    )
    metrics, points, qc = comparison.fit_paired_cycles(
        joined, target="qspect", support="crop"
    )
    assert len(metrics) == 2
    assert len(points) == 6
    assert qc[0]["status"] == "included"
    for day, factor in enumerate((1.04, 1.02, 1.01)):
        paired = [row for row in points if float(row["planar_day"]) == day]
        assert len(paired) == 2
        rates = {row["scenario"]: row["analysis_rate_cps"] for row in paired}
        assert rates["with_fov_dtcf"] / rates["without_fov_dtcf"] == pytest.approx(
            factor
        )


def test_cycle_is_excluded_when_one_of_first_three_maps_is_missing():
    rows = [
        _row(0, 7000.0, 700000.0, 800000.0),
        _row(1, 5000.0, 500000.0, 580000.0),
        _row(2, 3000.0, 300000.0, 360000.0),
    ]
    corrections = dict(
        [
            _correction(0, 700000.0, 1.04),
            _correction(2, 300000.0, 1.01),
        ]
    )
    joined = comparison.add_fov_correction_factors(
        rows, corrections, support="crop"
    )
    metrics, points, qc = comparison.fit_paired_cycles(
        joined, target="qspect", support="crop"
    )
    assert metrics == []
    assert points == []
    assert qc[0]["status"] == "excluded_incomplete_first_three"
    assert qc[0]["missing_fov_dtcf_timepoints"] == "Day1"
