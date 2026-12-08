import numpy as np
import pytest

from corrections.dead_time.analyze_sigma_candidates import native_deltas


def test_signed_native_delta_includes_half_overlap_then_excludes_overlap():
    before = np.array([[100., 100.], [100., 100.], [100., 100.]])
    after = before * np.array([[1.01], [1.04], [1.05]])
    delta, exclusive = native_deltas(before, after, np.array([1., 0.5, 0.]), 1.02)
    assert delta == pytest.approx(0)
    assert exclusive == pytest.approx(-1.0)
    delta_only_overlap, no_exclusive = native_deltas(
        before, after, np.array([0., 0.5, 0.]), 1.02,
    )
    assert delta_only_overlap == pytest.approx(2.0)
    assert np.isnan(no_exclusive)
