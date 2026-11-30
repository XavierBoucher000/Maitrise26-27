import numpy as np
import pytest

from crop_alignment.plot_qspect_center_on_planar import CropCenter
from crop_alignment.plot_qspect_z0_triptychs import image_extent


def test_crop_and_full_share_same_physical_center_and_crop_edges():
    crop = CropCenter(1, 170, 634, True)
    spacing = (2.3976, 2.3976)
    full = image_extent((1024, 256), spacing, crop.row)
    local = image_extent((464, 256), spacing, crop.row - crop.first_row)
    assert local[3] == pytest.approx(full[3] + crop.first_row * spacing[0] / 10)
    assert local[2] == pytest.approx(full[3] + crop.stop_row * spacing[0] / 10)
    assert np.mean(local[2:]) == pytest.approx(0)


def test_even_qspect_matrix_has_zero_between_two_middle_slices():
    n = 232
    spacing = 4.7952 / 10
    extent = image_extent((n, 128), (4.7952, 4.7952), (n - 1) / 2)
    assert extent[3] + (115 + 0.5) * spacing == pytest.approx(-spacing / 2)
    assert extent[3] + (116 + 0.5) * spacing == pytest.approx(spacing / 2)
