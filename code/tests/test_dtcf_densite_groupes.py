import numpy as np
import pytest

from corrections.dead_time.dtcf_densite_groupes import (
    compare_scan,
    local_density,
    redistribute,
)
from corrections.dead_time.dtcf_densite_empreinte import ac


def test_groups_in_physical_space_and_no_false_edge_dip():
    constant = np.full((7, 7), 8)
    np.testing.assert_allclose(local_density(constant, (1.0, 2.0), 4.0), constant)
    point = np.zeros((7, 7))
    point[3, 3] = 1.0
    averaged = local_density(point, (1.0, 2.0), 4.0)
    assert averaged[1, 2] > 0
    assert averaged[1, 1] == pytest.approx(0, abs=1e-12)


def test_locality_changes_factors_but_preserves_each_row_count_total():
    primary = np.array([[2., 3., 20.], [10., 20., 30.]])
    group_density = np.array([[1., 3., 100.], [4., 4., 4.]])
    line = np.array([1.1, 1.2])
    actual = redistribute(line, group_density, primary, strength=1)
    assert actual[0, 0] < line[0] < actual[0, -1]
    assert np.all(actual >= 1)
    np.testing.assert_allclose(actual[1], line[1])
    np.testing.assert_allclose((actual * primary).sum(axis=1), line * primary.sum(axis=1))


def test_disabled_locality_reproduces_gm_after_alignment():
    primary = {"AP": np.array([[2., 3., 7.]]), "PA": np.array([[7., 4., 1.]])}
    row = {
        "primary_by_head": primary, "pixel_spacing_mm": (2.4, 2.4),
        "heads": {
            "AP": {"density": primary["AP"], "row_dtcf": np.array([1.05])},
            "PA": {"density": primary["PA"], "row_dtcf": np.array([1.12])},
        },
    }
    actual, closure = compare_scan(row, 60, strength=0)
    expected = ac.geometric_mean(1.05 * primary["AP"], 1.12 * primary["PA"])
    np.testing.assert_allclose(actual, expected)
    assert closure < 1e-12


def test_uncovered_empty_rows_are_left_alone_but_not_uncovered_counts():
    density = np.ones((1, 2))
    line = np.array([np.nan])
    np.testing.assert_equal(redistribute(line, density, np.zeros((1, 2)), 0.5), 1)
    with pytest.raises(ValueError, match="outside"):
        redistribute(line, density, np.ones((1, 2)), 0.5)
