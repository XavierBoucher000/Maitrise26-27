from pathlib import Path

from pydicom.dataset import Dataset

from quality_control import generate_dicom_metadata_headers as metadata


def test_uses_acquisition_date_instead_of_study_or_folder_date():
    header = Dataset()
    header.AcquisitionDate = "20261030"
    header.SeriesDate = "20261029"
    header.StudyDate = "20261028"
    assert metadata.acquisition_date(header, Path("PT_2026-09-12_x")) == (
        "2026-10-30", "AcquisitionDate"
    )
    assert metadata.acquisition_date(None, Path("PT_2026-09-12_x")) == (
        "2026-09-12", "nom de l’export"
    )


def test_distinguishes_raw_and_reconstructed_tomo_and_ct_variants():
    assert metadata.series_kind("NM", "TRIPLE TOMO-Scan 2") == "TOMO_2"
    assert metadata.series_kind("NM", "TOMO WB-Scan 1") == "TOMO_1"
    assert metadata.series_kind("NM", "TOMO WB-Scan 1 [SC - AC ]") == "autre_NM"
    assert metadata.series_kind("CT", "ACCT [Transformed Object]-T6") == "ACCT_transforme"
    assert metadata.series_kind("PT", "WB QSPECT Day2") == "QSPECT"
    assert metadata.series_kind("PT", "WB QSPECT Day2-T6") == "autre_PT"


def test_technical_dump_keeps_nested_geometry_not_patient_names():
    header = Dataset()
    header.PatientName = "Example^Name"
    detector = Dataset()
    detector.ImagePositionPatient = None
    detector.ImageOrientationPatient = [1, 0, 0, 0, 0, -1]
    header.DetectorInformationSequence = [detector]
    output = "\n".join(metadata.technical_dump(header))
    assert "DetectorInformationSequence" in output
    assert "ImagePositionPatient: vide" in output
    assert "ImageOrientationPatient" in output
    assert "Example" not in output


def test_a_single_dicom_with_all_frames_is_not_incomplete():
    header = Dataset()
    header.NumberOfFrames = 384
    series = metadata.Series((Path("one.dcm"),), header, "TOMO WB-Scan 3",
                             "TOMO_3", "2026-10-30", "AcquisitionDate", 384, None)
    assert series.status == "complet selon l’export"
    assert "384 trames" in series.count
