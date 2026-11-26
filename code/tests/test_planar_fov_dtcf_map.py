from pathlib import Path
import csv

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from crop_alignment import planar_fov_dtcf_map as mapping


def _fov(index: int, inferior: float, superior: float) -> mapping.RawFOV:
    return mapping.RawFOV(
        scan_index=index,
        series_dir=Path(f"scan{index}"),
        study_date="20260519",
        acquisition_time="100000",
        position_mm=(0.0, 0.0, superior),
        longitudinal_direction=(0.0, 0.0, -1.0),
        longitudinal_dimension_mm=superior - inferior,
        inferior_coordinate_mm=inferior,
        superior_coordinate_mm=superior,
        frame_of_reference_uid="1.2.3",
    )


def _write_raw_series(
    root: Path,
    name: str,
    *,
    scan_index: int,
    study_date: str,
    series_date: str | None,
    acquisition_date: str | None,
    acquisition_time: str,
    pixel_value: int,
) -> Path:
    series_dir = root / name
    series_dir.mkdir()
    path = series_dir / "image.dcm"
    file_meta = FileMetaDataset()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(path, {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "NM"
    ds.SeriesDescription = f"TOMO WB-Scan {scan_index}"
    ds.InstanceNumber = 1
    ds.StudyDate = study_date
    if series_date is not None:
        ds.SeriesDate = series_date
    if acquisition_date is not None:
        ds.AcquisitionDate = acquisition_date
    ds.AcquisitionTime = acquisition_time
    ds.Rows = 1
    ds.Columns = 2
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = np.asarray([pixel_value, pixel_value + 1], dtype=np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return series_dir


def test_raw_fov_discovery_prioritizes_acquisition_date_and_cross_study_dedup(
    tmp_path,
):
    day29 = _write_raw_series(
        tmp_path,
        "true_day29_scan1",
        scan_index=1,
        study_date="20261029",
        series_date="20261029",
        acquisition_date="20261029",
        acquisition_time="081505",
        pixel_value=29,
    )
    copied_day30 = _write_raw_series(
        tmp_path,
        "day30_scan1_attached_to_day29_study",
        scan_index=1,
        study_date="20261029",
        series_date="20261030",
        acquisition_date="20261030",
        acquisition_time="082858",
        pixel_value=30,
    )
    true_day30 = _write_raw_series(
        tmp_path,
        "true_day30_scan1",
        scan_index=1,
        study_date="20261030",
        series_date="20261030",
        acquisition_date="20261030",
        acquisition_time="082858",
        pixel_value=30,
    )

    selected_day29 = mapping.discover_raw_fov_series(tmp_path, "20261029")
    selected_day30 = mapping.discover_raw_fov_series(tmp_path, "20261030")

    assert selected_day29 == {1: day29}
    assert selected_day30 == {1: true_day30}
    assert selected_day30[1] != copied_day30


def test_parse_external_dtcf_records_normalizes_patient_and_date():
    text = (
        "P-011- 2026-05-19\n"
        "Ret: 92.4 percent ID\\DTCF:1.034\\1.052\\1.023"
        "\\WSC:10\\20\\30\\Camera:T6\n\n"
        "P-0017 2026-09-21\n"
        "DTCF:1.000\\1.001\\1.000\\WSC:1\\2\\3\n"
        "P011 -2026- 07-02\n"
        "DTCF:1.003\\1.009\\1.002\\WSC:4\\5\\6\n"
    )
    records = mapping.parse_dtcf_comment_records(text)
    assert [(row.patient_id, row.study_date) for row in records] == [
        ("p11", "20260519"),
        ("p17", "20260921"),
        ("p11", "20260702"),
    ]
    assert records[0].dtcf_values == (1.034, 1.052, 1.023)
    assert records[0].wsc_values == (10.0, 20.0, 30.0)


def test_fov_union_maps_to_crop_and_overlap_uses_mean_dtcf():
    fovs = [
        _fov(1, 200.0, 300.0),
        _fov(2, 110.0, 210.0),
        _fov(3, 20.0, 120.0),
    ]
    mapped = mapping.map_fovs_to_planar_rows(
        fovs, crop_top=100, crop_bottom=380, planar_rows=512
    )
    assert mapped[0]["row_top"] == 100
    assert mapped[-1]["row_bottom"] == 380

    factors, coverage = mapping.build_dtcf_row_map(
        mapped,
        dtcf_values=(1.1, 1.2, 1.3),
        planar_rows=512,
        crop_top=100,
        crop_bottom=380,
    )
    assert np.all(np.isnan(factors[:100]))
    assert np.all(np.isnan(factors[380:]))
    assert np.any(coverage == 2)
    assert np.allclose(factors[coverage == 2][:5], 1.15)

    overlaps = mapping.overlap_rows(mapped, (1.1, 1.2, 1.3))
    assert overlaps[0]["overlap_mm"] == 10.0
    assert overlaps[0]["overlap_percent_of_fov"] == 10.0
    assert overlaps[0]["mean_dtcf"] == 1.15
    assert overlaps[1]["mean_dtcf"] == 1.25


def test_rowwise_dtcf_leaves_rows_outside_crop_unchanged():
    image = np.ones((4, 3), dtype=float)
    corrected = mapping.apply_rowwise_dtcf(
        image, np.asarray([np.nan, 1.1, 1.2, np.nan])
    )
    assert np.allclose(corrected[0], 1.0)
    assert np.allclose(corrected[1], 1.1)
    assert np.allclose(corrected[2], 1.2)
    assert np.allclose(corrected[3], 1.0)


def test_remap_fov_rows_preserves_relative_boundaries_in_cropped_image():
    fovs = [
        _fov(1, 200.0, 300.0),
        _fov(2, 110.0, 210.0),
        _fov(3, 20.0, 120.0),
    ]
    mapped = mapping.map_fovs_to_planar_rows(
        fovs, crop_top=100, crop_bottom=380, planar_rows=512
    )
    qspect_mapped = mapping.remap_fov_rows_to_image(
        mapped, crop_top=100, crop_bottom=380, target_rows=140
    )
    assert qspect_mapped[0]["row_top"] == 0
    assert qspect_mapped[-1]["row_bottom"] == 140
    assert np.isclose(
        qspect_mapped[1]["row_top_float"] / 140.0,
        (mapped[1]["row_top_float"] - 100.0) / 280.0,
    )


def test_count_correction_metrics_are_count_weighted_inside_crop():
    image = np.asarray([[100.0], [10.0], [1.0], [999.0]])
    factors = np.asarray([1.1, 1.2, 1.3, np.nan])
    metrics = mapping.count_correction_metrics(image, factors, 0, 3)
    expected_corrected = 100.0 * 1.1 + 10.0 * 1.2 + 1.0 * 1.3
    assert metrics["observed_primary_counts"] == 111.0
    assert metrics["corrected_primary_counts"] == expected_corrected
    assert np.isclose(metrics["effective_count_dtcf"], expected_corrected / 111.0)


def test_global_fov_comparison_pairs_by_acquisition_date(tmp_path):
    global_path = tmp_path / "global.csv"
    with global_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "patient",
                "cycle",
                "datetime",
                "rwo_mean_cps",
                "dtcf",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "patient": "p11",
                "cycle": "2026-07__Studies",
                "datetime": "2026-07-01 09:15:05",
                "rwo_mean_cps": 10000.0,
                "dtcf": 1.01,
            }
        )
    rows = mapping.build_global_fov_comparison_rows(
        [
            {
                "patient_id": "p11",
                "cycle_id": "2026-07__Studies",
                "cycle_label": "P11 — juillet 2026",
                "timepoint": "Day1",
                "study_date": "20260701",
                "effective_count_dtcf": 1.02,
            }
        ],
        global_path,
    )
    assert len(rows) == 1
    assert rows[0]["timepoint"] == "Day1"
    assert rows[0]["global_count_increase_percent"] == pytest.approx(1.0)
    assert rows[0]["fov_count_increase_percent"] == pytest.approx(2.0)
    assert rows[0]["fov_minus_global_percentage_points"] == pytest.approx(1.0)


def test_fov_contributions_sum_to_total_count_increase_with_overlap():
    fovs = [
        _fov(1, 200.0, 300.0),
        _fov(2, 110.0, 210.0),
        _fov(3, 20.0, 120.0),
    ]
    mapped = mapping.map_fovs_to_planar_rows(
        fovs, crop_top=100, crop_bottom=380, planar_rows=512
    )
    factors, coverage = mapping.build_dtcf_row_map(
        mapped,
        dtcf_values=(1.1, 1.2, 1.3),
        planar_rows=512,
        crop_top=100,
        crop_bottom=380,
    )
    image = np.arange(512, dtype=float)[:, None] + 1.0
    total = mapping.count_correction_metrics(image, factors, 100, 380)
    contributions = mapping.fov_count_correction_contributions(
        image,
        mapped,
        (1.1, 1.2, 1.3),
        coverage,
        100,
        380,
    )
    assert np.isclose(
        sum(row["contribution_percent_total_observed"] for row in contributions),
        total["count_increase_percent"],
    )
