import numpy as np
import pytest

from corrections.dead_time import dtcf_densite_empreinte as m


def test_detector_rates_close_observed_counts_for_nonuniform_exposure():
    _, footprint, dt = m.moving_footprint(16, 2, 11, 4, 6)
    expected_density = np.arange(1, 17)[:, None] * np.ones((1, 4))
    pixel_area = 0.04
    counts = expected_density * pixel_area * footprint.sum(axis=0)[:, None] * dt
    density, rates, dwell = m.density_and_detector_rate(counts, pixel_area, footprint, dt)
    np.testing.assert_allclose(density, expected_density)
    assert np.ptp(dwell) > 0
    assert rates.sum() * dt == pytest.approx(counts.sum())


def test_integrated_cps_are_invariant_to_pixel_size_for_uniform_density():
    def integrate(rows, columns, row_mm, col_mm):
        _, footprint, dt = m.moving_footprint(rows, row_mm, 9, 3, 8, step_mm=1.3)
        area = row_mm * col_mm / 100.0
        dwell = footprint.sum(axis=0) * dt
        counts = 20.0 * area * dwell[:, None] * np.ones((1, columns))
        return m.density_and_detector_rate(counts, area, footprint, dt)[1]

    np.testing.assert_allclose(integrate(12, 8, 2, 2), integrate(6, 4, 4, 4))


def test_projection_of_dtcfs_is_exposure_weighted():
    footprint = np.asarray([[1, 0.5, 0], [0, 0.5, 0]])
    row_dtcf = m.exposure_weighted_row_factors(footprint, np.asarray([1.02, 1.06]))
    np.testing.assert_allclose(row_dtcf[:2], [1.02, 1.04])
    assert np.isnan(row_dtcf[2])


def test_positive_counts_outside_footprint_are_not_silently_ignored():
    with pytest.raises(ValueError, match="outside"):
        m.density_and_detector_rate(np.ones((2, 1)), 1.0, np.array([[1, 0]]), 1.0)
