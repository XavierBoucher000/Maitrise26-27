import numpy as np

from corrections.dead_time.compare_density_methods import matched_crop


def test_comparators_use_identical_crop_and_siemens_gain_is_count_weighted():
    observed = np.array([[100.], [20.], [80.], [100.]])
    ref = {"crop_top": 1, "crop_bottom": 3, "row_factors": [np.nan, 1.02, 1.05, np.nan]}
    row = {"observed": observed, "reference": ref}
    support, images, origin = matched_crop(row, {"global": observed * 1.03})
    assert origin == 1
    np.testing.assert_allclose(support, [[20.], [80.]])
    np.testing.assert_allclose(images["global"].sum() / support.sum(), 1.03)
    np.testing.assert_allclose(images["siemens"].sum() / support.sum(), 1.044)
    ref["row_factors"][1] = np.nan
    assert matched_crop(row, {"global": observed * 1.03}) is None
