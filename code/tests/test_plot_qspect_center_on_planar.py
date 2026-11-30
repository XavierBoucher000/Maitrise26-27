import pytest

from crop_alignment.plot_qspect_center_on_planar import parse_crop_centers


def test_uses_applied_crop_and_zero_based_indices():
    centers = parse_crop_centers(
        "1.00 | Day1 | 44:508 | 170:634 | +30.21 | 35.00 | 0.967 | 0.017 | 1.68 | True\n"
        "2.00 | Day2 | 44:509 | 105:570 | +14.63 | 19.90 | 0.988 | 0.021 | 1.92 | False\n"
        "2.00 | Day2 | 1665.4 | 1859.8 | 1993.7 | 0.835 | 0.933 | +11.67\n"
    )
    assert [record.row for record in centers] == [401.5, 337.0]
    assert [record.accepted for record in centers] == [True, False]


def test_duplicate_day_is_not_silently_overwritten():
    row = "1.00 | Day1 | 44:508 | 170:634 | +30.21 | 35.00 | 0.967 | 0.017 | 1.68 | True\n"
    with pytest.raises(ValueError, match="Invalid crop entry"):
        parse_crop_centers(2 * row)
