import numpy as np
import pytest

from corrections.dead_time import dtcf_densite_empreinte as line
from corrections.dead_time import dtcf_densite_gaussienne as gaussian


def test_probability_by_visible_rate_times_distance_weight():
    # A distant row with more counts need not carry more weight than a closer one.
    visible = np.array([[30., 20., 0., 100.]])
    actual = gaussian.effective_rates(visible, row_mm=10, sigma_mm=10)
    probability = (30 + 20 * np.exp(-0.5) + 100 * np.exp(-4.5)) / 150
    assert actual[0, 0] == pytest.approx(150 * probability)
    assert np.all(actual <= 150)


def test_only_visible_contributions_and_target_exposure_are_used():
    rates = np.array([20_000., 30_000., 90_000.])
    footprint = np.array([[1., 0.5, 0.], [0., 1., 0.]])
    factors = gaussian.gaussian_row_factors(rates, footprint, 10, 10, 0.632)
    assert factors[0] == pytest.approx(line._dtcf(20_000 + 15_000 * np.exp(-0.5), 0.632))
    first = line._dtcf(15_000 + 20_000 * np.exp(-0.5), 0.632)
    second = line._dtcf(30_000, 0.632)
    assert factors[1] == pytest.approx((0.5 * first + second) / 1.5)
    assert np.isnan(factors[2])


def test_uniform_weights_reproduce_reference_and_narrower_width_reduces_gain():
    rates = np.array([20_000., 0., 90_000.])
    footprint = np.array([[1., 1., 0.2], [0., 1., 1.]])
    totals = footprint @ rates
    reference = line.exposure_weighted_row_factors(
        footprint, np.array([line._dtcf(rate, 0.632) for rate in totals]),
    )
    narrow = gaussian.gaussian_row_factors(rates, footprint, 10, 5, 0.632)
    wide = gaussian.gaussian_row_factors(rates, footprint, 10, 30, 0.632)
    uniform = gaussian.gaussian_row_factors(rates, footprint, 10, np.inf, 0.632)
    np.testing.assert_allclose(uniform, reference)
    assert np.all(narrow <= wide) and np.all(wide <= uniform)


def test_no_counts_no_correction():
    actual = gaussian.gaussian_row_factors(np.zeros(3), np.ones((2, 3)), 2.4, 50, 0.632)
    np.testing.assert_equal(actual, 1)


def test_central_sigma_bands_clip_to_the_detector_and_do_not_overlap():
    bands = gaussian.sigma_coverage_bands((5, 10, 20), -19.35, 19.35)
    np.testing.assert_allclose([width for _, width, _ in bands], [10, 20, 38.7])
    assert bands[1][2] == [(-10, -5), (5, 10)]
    assert bands[2][2] == [(-19.35, -10), (10, 19.35)]
