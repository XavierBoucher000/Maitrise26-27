"""Map Q/SPECT FOV-specific DTCFs onto the matched planar crop.

The Siemens whole-body Q/SPECT acquisition contains three overlapping SPECT
fields of view (FOVs).  The reconstructed Q/SPECT volume and the planar WB
image do not share a directly usable planar ``ImagePositionPatient``.  This
module therefore combines two independent pieces of information:

1. the existing longitudinal-profile registration maps the complete Q/SPECT
   coverage onto rows of the planar WB image;
2. the raw ``TOMO WB-Scan 1/2/3`` headers provide the relative physical FOV
   positions and longitudinal dimensions.

The raw FOV union is mapped affinely onto the registered Q/SPECT crop.  This
preserves the DICOM-measured FOV lengths, separations, and overlaps while
absorbing the fixed origin offset between raw detector and reconstructed
coordinates.  In rows covered by two FOVs, the row factor is the arithmetic
mean of their two DTCFs.  Rows outside the Q/SPECT crop are deliberately left
undefined (NaN); no correction is silently extrapolated outside the target
coverage.

DTCFs are read first from Q/SPECT ``ImageComments``.  If anonymization removed
that field, a technical text export can be supplied.  Missing values are never
estimated from the planar data.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pydicom

import corrections.ct_attenuation.attenuation_correction as ac
from core import (
    dicom_series_dedup,
    figure_layout,
    planar_processing,
    qspect_processing,
    study_layout,
)
from core.project_paths import DATA_ROOT, FIG_ROOT
from crop_alignment import planar_qspect_profile_crop
from retention_excretion import planar_total_counts_retention


OUTPUT_DIR = figure_layout.patient_cycle_dir(__file__)
DEFAULT_DTCF_METADATA_PATH = (
    DATA_ROOT / "technical_metadata" / "qspect_dtcf_image_comments.txt"
)

FOV_COLORS = {1: "#0072B2", 2: "#E69F00", 3: "#009E73"}
FOV_LABELS = {1: "Scan 1 — supérieur", 2: "Scan 2 — central", 3: "Scan 3 — inférieur"}

FOV_TABLE_PATH = OUTPUT_DIR / "fov_dtcf_control_table.csv"
OVERLAP_TABLE_PATH = OUTPUT_DIR / "fov_overlap_control_table.csv"
TIMEPOINT_QC_PATH = OUTPUT_DIR / "fov_dtcf_timepoint_qc.csv"
COUNT_CORRECTION_TABLE_PATH = OUTPUT_DIR / "dtcf_count_correction_table.csv"
FOV_CONTRIBUTION_TABLE_PATH = OUTPUT_DIR / "dtcf_fov_contribution_table.csv"
REGION_FIGURE_PATH = OUTPUT_DIR / "01_fov_regions_on_planar.png"
DTCF_FIGURE_PATH = OUTPUT_DIR / "02_dtcf_profile_on_planar.png"
COUNT_CORRECTION_FIGURE_PATH = OUTPUT_DIR / "03_dtcf_effect_on_primary_counts.png"
QSPECT_REGION_FIGURE_PATH = OUTPUT_DIR / "04_fov_regions_on_qspect.png"
SIDE_BY_SIDE_FIGURE_PATH = OUTPUT_DIR / "05_fov_regions_planar_qspect_side_by_side.png"
FOV_CONTRIBUTION_FIGURE_PATH = OUTPUT_DIR / "06_dtcf_contribution_by_fov.png"
REPORT_PATH = OUTPUT_DIR / "methodologie_et_controles.txt"

SHARED_OUTPUT_DIR = figure_layout.shared_dir(__file__)
SHARED_EFFECT_FIGURE_PATH = SHARED_OUTPUT_DIR / "01_dtcf_effect_all_patient_cycles.png"
SHARED_FACTOR_TABLE_FIGURE_PATH = SHARED_OUTPUT_DIR / "02_dtcf_factors_by_fov_table.png"
SHARED_FOV_CONTRIBUTION_FIGURE_PATH = SHARED_OUTPUT_DIR / "03_dtcf_contribution_by_fov.png"
SHARED_GLOBAL_COMPARISON_FIGURE_PATH = SHARED_OUTPUT_DIR / "04_dtcf_fov_vs_global.png"
SHARED_FACTOR_TABLE_CSV_PATH = SHARED_OUTPUT_DIR / "dtcf_factors_all_patient_cycles.csv"
SHARED_CONTRIBUTION_CSV_PATH = SHARED_OUTPUT_DIR / "dtcf_fov_contributions_all_patient_cycles.csv"
SHARED_GLOBAL_COMPARISON_CSV_PATH = SHARED_OUTPUT_DIR / "dtcf_fov_vs_global.csv"
PIXEL_COMPARISON_CSV_PATH = (
    SHARED_OUTPUT_DIR.parent.parent / "dtcf_two_zone_hotspot" / "shared" / "comparaison_dtcf_ligne_pixel.csv"
)
SHARED_METHOD_STYLES = (
    ("global", "Global", ""),
    ("fov", "Siemens par FOV", ""),
    ("pixel_continu", "Pixel · continu", "///"),
    ("pixel_deux_zones", "Pixel · deux zones", "xx"),
)
GLOBAL_DEAD_TIME_CSV_PATH = (
    FIG_ROOT
    / "corrections"
    / "dead_time"
    / "generate_planar_dead_time_report"
    / "shared"
    / "global_dead_time_rates_all_patients.csv"
)

MONTH_NAMES_FR = {
    "01": "janvier",
    "02": "février",
    "03": "mars",
    "04": "avril",
    "05": "mai",
    "06": "juin",
    "07": "juillet",
    "08": "août",
    "09": "septembre",
    "10": "octobre",
    "11": "novembre",
    "12": "décembre",
}

CYCLE_COLORS = {
    ("p11", "2026-05__Studies"): "#1F77B4",
    ("p11", "2026-07__Studies"): "#6F4C9B",
    ("p8", "2026-06__Studies"): "#D62728",
    ("p17", "2026-09__Studies"): "#2CA02C",
    ("p17", "2026-10__Studies"): "#00876C",
}


@dataclass(frozen=True)
class DTCFRecord:
    patient_id: str
    study_date: str
    dtcf_values: tuple[float, ...]
    wsc_values: tuple[float, ...]
    source: str


@dataclass(frozen=True)
class RawFOV:
    scan_index: int
    series_dir: Path
    study_date: str
    acquisition_time: str
    position_mm: tuple[float, float, float]
    longitudinal_direction: tuple[float, float, float]
    longitudinal_dimension_mm: float
    inferior_coordinate_mm: float
    superior_coordinate_mm: float
    frame_of_reference_uid: str
    image_orientation_patient: tuple[float, ...] = ()
    field_of_view_dimensions_mm: tuple[float, ...] = ()
    field_of_view_shape: str = ""


def normalize_patient_id(value: Any) -> str:
    """Normalize identifiers such as P-011 and P0017 to p11 and p17."""
    match = re.search(r"\bp\s*[-_ ]?\s*0*(\d+)\b", str(value), re.IGNORECASE)
    if match is None:
        raise ValueError(f"Cannot normalize patient identifier: {value!r}")
    return f"p{int(match.group(1))}"


def normalize_study_date(value: Any) -> str:
    text = str(value or "").strip()
    match = re.search(r"(20\d{2})\s*[-/]?\s*(\d{2})\s*[-/]?\s*(\d{2})", text)
    if match is None:
        raise ValueError(f"Cannot normalize study date: {value!r}")
    return "".join(match.groups())


def cycle_display_label(patient_id: str, cycle_id: str) -> str:
    patient = normalize_patient_id(patient_id).upper()
    year, month = str(cycle_id)[:7].split("-")
    return f"{patient} — {MONTH_NAMES_FR.get(month, month)} {year}"


def injected_activity_for_cycle(patient_id: str, cycle_id: str) -> float:
    """Read the administered activity from the configured cycle worksheet."""
    key = (normalize_patient_id(patient_id), str(cycle_id))
    configured = planar_total_counts_retention.DATASETS.get(key)
    if configured is None:
        return float("nan")
    rows = planar_total_counts_retention._table_rows(
        Path(configured["urine_csv"]),
        worksheet_name=configured.get("urine_worksheet_name"),
    )
    for row in rows:
        for column, raw_value in enumerate(row):
            label = str(raw_value).strip().lower()
            if label not in {"injected acctivity", "injected activity"}:
                continue
            value = planar_total_counts_retention._csv_number(
                planar_total_counts_retention._next_nonempty(row, column)
            )
            if value is not None and np.isfinite(value) and value > 0.0:
                return float(value)
    return float("nan")


def _numeric_vector_after_label(text: str, label: str) -> tuple[float, ...]:
    match = re.search(
        rf"\b{re.escape(label)}\b\s*:\s*"
        r"([0-9.eE+\-]+(?:\\[0-9.eE+\-]+)*)",
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        return ()
    values = []
    for token in match.group(1).split("\\"):
        try:
            value = float(token)
        except ValueError:
            return ()
        if not np.isfinite(value):
            return ()
        values.append(value)
    return tuple(values)


def parse_dtcf_comment_records(text: str, source: str = "external_text") -> list[DTCFRecord]:
    """Parse patient/date blocks containing ``DTCF:a\\b\\c`` and WSC values."""
    header_pattern = re.compile(
        r"(?im)^\s*(p\s*[-_ ]?\s*0*\d+)\D+"
        r"(20\d{2}\s*[-/]\s*\d{2}\s*[-/]\s*\d{2})"
        r"(?:\s+\d{1,2}:\d{2})?\s*$"
    )
    headers = list(header_pattern.finditer(str(text)))
    records: list[DTCFRecord] = []
    for index, header in enumerate(headers):
        block_end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        block = text[header.end() : block_end]
        dtcf_values = _numeric_vector_after_label(block, "DTCF")
        wsc_values = _numeric_vector_after_label(block, "WSC")
        if not dtcf_values:
            continue
        records.append(
            DTCFRecord(
                patient_id=normalize_patient_id(header.group(1)),
                study_date=normalize_study_date(header.group(2)),
                dtcf_values=dtcf_values,
                wsc_values=wsc_values,
                source=source,
            )
        )
    return records


def load_external_dtcf_records(path: Path | None) -> list[DTCFRecord]:
    if path is None or not Path(path).exists():
        return []
    path = Path(path)
    return parse_dtcf_comment_records(
        path.read_text(encoding="utf-8", errors="replace"),
        source=str(path),
    )


def _dtcf_record_from_qspect_header(
    qspect: Mapping[str, Any], patient_id: str
) -> DTCFRecord | None:
    first_file = next(iter(sorted(Path(qspect["series_dir"]).glob("*.dcm"))), None)
    if first_file is None:
        return None
    ds = pydicom.dcmread(first_file, stop_before_pixels=True, force=True)
    comments = str(getattr(ds, "ImageComments", "") or "")
    dtcf_values = _numeric_vector_after_label(comments, "DTCF")
    if not dtcf_values:
        return None
    return DTCFRecord(
        patient_id=normalize_patient_id(patient_id),
        study_date=normalize_study_date(getattr(ds, "StudyDate", "")),
        dtcf_values=dtcf_values,
        wsc_values=_numeric_vector_after_label(comments, "WSC"),
        source=f"DICOM ImageComments: {first_file}",
    )


def resolve_dtcf_record(
    qspect: Mapping[str, Any],
    patient_id: str,
    external_records: Sequence[DTCFRecord],
) -> DTCFRecord | None:
    direct = _dtcf_record_from_qspect_header(qspect, patient_id)
    if direct is not None:
        return direct
    date = normalize_study_date(qspect.get("study_date"))
    patient = normalize_patient_id(patient_id)
    matches = [
        record
        for record in external_records
        if record.patient_id == patient and record.study_date == date
    ]
    if len(matches) > 1:
        raise ValueError(f"Multiple external DTCF records match {patient} on {date}")
    return matches[0] if matches else None


def _raw_fov_scan_index(description: Any) -> int | None:
    normalized = re.sub(r"[._-]+", " ", str(description or "")).strip()
    match = re.fullmatch(
        r"(?:TRIPLE\s+)?TOMO(?:\s+WB)?\s+Scan\s+([1-9]\d*)",
        normalized,
        flags=re.IGNORECASE,
    )
    return None if match is None else int(match.group(1))


def _first_dicom(series_dir: Path) -> Path | None:
    return next(iter(sorted(Path(series_dir).glob("*.dcm"))), None)


def _dicom_datetime(study_date: Any, acquisition_time: Any) -> datetime | None:
    return qspect_processing.parse_dicom_datetime(study_date, acquisition_time)


def _normalized_optional_date(value: Any) -> str | None:
    try:
        return normalize_study_date(value)
    except ValueError:
        return None


def _raw_series_effective_date(ds: Any) -> str | None:
    """Return the best acquisition date available for one raw TOMO series.

    MIM exports can attach a copied series to a different ``StudyDate`` while
    preserving its true ``AcquisitionDate`` and ``SeriesDate``.  Spatial FOV
    matching must therefore use the acquisition date first and treat the study
    date only as a final fallback.
    """
    for attribute in ("AcquisitionDate", "SeriesDate", "StudyDate"):
        date = _normalized_optional_date(getattr(ds, attribute, None))
        if date is not None:
            return date
    return None


def _raw_series_date_match_score(ds: Any, target_date: str) -> int:
    """Count DICOM date fields agreeing with the target acquisition day."""
    normalized_target = normalize_study_date(target_date)
    return sum(
        _normalized_optional_date(getattr(ds, attribute, None)) == normalized_target
        for attribute in ("AcquisitionDate", "SeriesDate", "StudyDate")
    )


def discover_raw_fov_series(root_dir: Path, study_date: str) -> dict[int, Path]:
    """Return one raw TOMO series per Scan 1/2/3 for an acquisition date.

    Date priority is ``AcquisitionDate`` -> ``SeriesDate`` -> ``StudyDate``.
    Pixel-identical copies are collapsed even when MIM attached them to
    different studies.  If distinct acquisitions remain for the same scan and
    day, the ambiguity is rejected rather than guessed.
    """
    target_date = normalize_study_date(study_date)
    candidates: list[Path] = []
    metadata: dict[Path, dict[str, Any]] = {}
    for series_dir in qspect_processing.find_dicom_series_dirs(Path(root_dir)):
        first_file = _first_dicom(series_dir)
        if first_file is None:
            continue
        ds = pydicom.dcmread(
            first_file,
            stop_before_pixels=True,
            force=True,
            specific_tags=[
                "SeriesDescription",
                "AcquisitionDate",
                "SeriesDate",
                "StudyDate",
                "AcquisitionTime",
            ],
        )
        scan_index = _raw_fov_scan_index(getattr(ds, "SeriesDescription", ""))
        if scan_index is None:
            continue
        effective_date = _raw_series_effective_date(ds)
        if effective_date != target_date:
            continue
        candidates.append(series_dir)
        metadata[series_dir] = {
            "scan_index": scan_index,
            "effective_date": effective_date,
            "date_match_score": _raw_series_date_match_score(ds, target_date),
            "acquisition_datetime": _dicom_datetime(
                effective_date, getattr(ds, "AcquisitionTime", None)
            ),
        }

    grouped: dict[int, list[Path]] = {}
    for series_dir in candidates:
        grouped.setdefault(metadata[series_dir]["scan_index"], []).append(series_dir)
    selected: dict[int, Path] = {}
    for scan_index, options in grouped.items():
        # DICOM duplicate helpers intentionally include StudyDate in their
        # general identity key.  Here, cross-study MIM copies are expected, so
        # collapse candidates directly by their complete PixelData hash.
        unique_by_hash: dict[str, Path] = {}
        for option in sorted(options, key=lambda path: str(path)):
            pixel_hash = dicom_series_dedup.series_pixel_sha256(option)
            representative = unique_by_hash.get(pixel_hash)
            if representative is None:
                unique_by_hash[pixel_hash] = option
                continue
            current_score = metadata[option]["date_match_score"]
            representative_score = metadata[representative]["date_match_score"]
            if current_score > representative_score:
                unique_by_hash[pixel_hash] = option

        unique = list(unique_by_hash.values())
        if len(unique) != 1:
            names = "; ".join(sorted(path.name for path in unique))
            raise ValueError(
                f"Ambiguous raw Scan {scan_index} on {study_date}: {names}"
            )
        selected[scan_index] = unique[0]
    return selected


def read_raw_fov(series_dir: Path, scan_index: int) -> RawFOV:
    first_file = _first_dicom(series_dir)
    if first_file is None:
        raise ValueError(f"No DICOM file in {series_dir}")
    ds = pydicom.dcmread(first_file, stop_before_pixels=True, force=True)
    sequence = getattr(ds, "DetectorInformationSequence", None)
    if not sequence:
        raise ValueError(f"DetectorInformationSequence missing in {series_dir}")
    item = sequence[0]
    position = np.asarray(getattr(item, "ImagePositionPatient", ()), dtype=float)
    orientation = np.asarray(getattr(item, "ImageOrientationPatient", ()), dtype=float)
    dimensions = np.asarray(getattr(item, "FieldOfViewDimensions", ()), dtype=float)
    if position.size != 3 or orientation.size != 6 or dimensions.size < 2:
        raise ValueError(f"Incomplete FOV geometry in {series_dir}")

    directions = (orientation[:3], orientation[3:])
    longitudinal_index = int(np.argmax([abs(vector[2]) for vector in directions]))
    longitudinal_direction = np.asarray(directions[longitudinal_index], dtype=float)
    norm = float(np.linalg.norm(longitudinal_direction))
    if norm <= 0.0:
        raise ValueError(f"Invalid FOV orientation in {series_dir}")
    longitudinal_direction /= norm
    dimension = float(dimensions[longitudinal_index])
    if dimension <= 0.0:
        raise ValueError(f"Invalid FOV dimension in {series_dir}")
    endpoint = position + longitudinal_direction * dimension
    coordinates = (float(position[2]), float(endpoint[2]))
    return RawFOV(
        scan_index=int(scan_index),
        series_dir=Path(series_dir),
        study_date=normalize_study_date(getattr(ds, "StudyDate", "")),
        acquisition_time=str(getattr(ds, "AcquisitionTime", "") or ""),
        position_mm=tuple(float(value) for value in position),
        longitudinal_direction=tuple(float(value) for value in longitudinal_direction),
        longitudinal_dimension_mm=dimension,
        inferior_coordinate_mm=min(coordinates),
        superior_coordinate_mm=max(coordinates),
        frame_of_reference_uid=str(getattr(ds, "FrameOfReferenceUID", "") or ""),
        image_orientation_patient=tuple(float(value) for value in orientation),
        field_of_view_dimensions_mm=tuple(float(value) for value in dimensions),
        field_of_view_shape=str(getattr(item, "FieldOfViewShape", "") or ""),
    )


def map_fovs_to_planar_rows(
    fovs: Sequence[RawFOV], crop_top: int, crop_bottom: int, planar_rows: int
) -> list[dict[str, Any]]:
    """Affinely map the raw FOV union onto the profile-matched planar crop."""
    if crop_top < 0 or crop_bottom <= crop_top or crop_bottom > planar_rows:
        raise ValueError("Invalid planar crop bounds")
    if not fovs:
        raise ValueError("At least one raw FOV is required")
    union_inferior = min(fov.inferior_coordinate_mm for fov in fovs)
    union_superior = max(fov.superior_coordinate_mm for fov in fovs)
    union_length = union_superior - union_inferior
    if union_length <= 0.0:
        raise ValueError("Raw FOV union has no longitudinal extent")
    crop_height = crop_bottom - crop_top

    def coordinate_to_row(coordinate: float) -> float:
        fraction = (union_superior - coordinate) / union_length
        return crop_top + fraction * crop_height

    rows = []
    for fov in sorted(fovs, key=lambda item: item.scan_index):
        row_top = coordinate_to_row(fov.superior_coordinate_mm)
        row_bottom = coordinate_to_row(fov.inferior_coordinate_mm)
        rows.append(
            {
                "fov": fov,
                "row_top_float": float(row_top),
                "row_bottom_float": float(row_bottom),
                "row_top": max(crop_top, int(np.floor(row_top))),
                "row_bottom": min(crop_bottom, int(np.ceil(row_bottom))),
                "raw_union_inferior_mm": union_inferior,
                "raw_union_superior_mm": union_superior,
                "raw_union_length_mm": union_length,
            }
        )
    return rows


def build_dtcf_row_map(
    mapped_fovs: Sequence[Mapping[str, Any]],
    dtcf_values: Sequence[float],
    planar_rows: int,
    crop_top: int,
    crop_bottom: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one DTCF per planar row and the number of covering FOVs."""
    if len(mapped_fovs) != len(dtcf_values):
        raise ValueError("One DTCF is required for every mapped FOV")
    sums = np.zeros(planar_rows, dtype=float)
    coverage = np.zeros(planar_rows, dtype=int)
    for mapped, dtcf in zip(mapped_fovs, dtcf_values):
        value = float(dtcf)
        if not np.isfinite(value) or value < 1.0:
            raise ValueError(f"Invalid DTCF: {dtcf}")
        top = int(mapped["row_top"])
        bottom = int(mapped["row_bottom"])
        sums[top:bottom] += value
        coverage[top:bottom] += 1
    factors = np.full(planar_rows, np.nan, dtype=float)
    valid = coverage > 0
    factors[valid] = sums[valid] / coverage[valid]
    if np.any(coverage[crop_top:crop_bottom] == 0):
        raise ValueError("At least one row inside the Q/SPECT crop has no FOV coverage")
    return factors, coverage


def remap_fov_rows_to_image(
    mapped_fovs: Sequence[Mapping[str, Any]],
    crop_top: int,
    crop_bottom: int,
    target_rows: int,
) -> list[dict[str, Any]]:
    """Express the profile-crop FOV boundaries in another cropped image.

    The Q/SPECT projection and the planar crop represent the same registered
    longitudinal coverage but have different matrix sizes.  Only a normalized
    longitudinal change of sampling is applied here; no additional
    registration is fitted from the displayed images.
    """
    crop_height = int(crop_bottom) - int(crop_top)
    if crop_height <= 0 or int(target_rows) <= 0:
        raise ValueError("Crop and target image must have a positive height")
    output: list[dict[str, Any]] = []
    for mapped in mapped_fovs:
        top = (
            float(mapped["row_top_float"]) - float(crop_top)
        ) / crop_height * int(target_rows)
        bottom = (
            float(mapped["row_bottom_float"]) - float(crop_top)
        ) / crop_height * int(target_rows)
        output.append(
            {
                **mapped,
                "row_top_float": float(np.clip(top, 0.0, target_rows)),
                "row_bottom_float": float(np.clip(bottom, 0.0, target_rows)),
                "row_top": int(np.clip(np.floor(top), 0, target_rows)),
                "row_bottom": int(np.clip(np.ceil(bottom), 0, target_rows)),
            }
        )
    return output


def apply_rowwise_dtcf(
    primary_image: np.ndarray, row_factors: np.ndarray
) -> np.ndarray:
    """Multiply a primary planar image by its FOV-specific row correction."""
    image = np.asarray(primary_image, dtype=float)
    factors = np.asarray(row_factors, dtype=float)
    if image.ndim != 2 or factors.shape != (image.shape[0],):
        raise ValueError("row_factors must contain one value per image row")
    corrected = image.copy()
    valid = np.isfinite(factors)
    corrected[valid, :] *= factors[valid, None]
    return corrected


def count_correction_metrics(
    primary_image: np.ndarray,
    row_factors: np.ndarray,
    crop_top: int,
    crop_bottom: int,
) -> dict[str, float]:
    """Summarize the FOV-DTCF effect on primary counts inside the crop."""
    image = np.asarray(primary_image, dtype=float)
    if crop_top < 0 or crop_bottom <= crop_top or crop_bottom > image.shape[0]:
        raise ValueError("Invalid crop bounds for count correction")
    corrected = apply_rowwise_dtcf(image, row_factors)
    observed_counts = float(np.sum(image[crop_top:crop_bottom, :]))
    corrected_counts = float(np.sum(corrected[crop_top:crop_bottom, :]))
    if observed_counts <= 0.0 or corrected_counts <= 0.0:
        raise ValueError("Primary counts must be positive")
    effective_dtcf = corrected_counts / observed_counts
    return {
        "observed_primary_counts": observed_counts,
        "corrected_primary_counts": corrected_counts,
        "effective_count_dtcf": effective_dtcf,
        "count_increase_percent": 100.0 * (effective_dtcf - 1.0),
        "estimated_observed_count_loss_percent": 100.0
        * (1.0 - 1.0 / effective_dtcf),
    }


def fov_count_correction_contributions(
    primary_image: np.ndarray,
    mapped_fovs: Sequence[Mapping[str, Any]],
    dtcf_values: Sequence[float],
    coverage_count: np.ndarray,
    crop_top: int,
    crop_bottom: int,
) -> list[dict[str, float | int]]:
    """Decompose the total count increase into three additive FOV terms.

    Counts in an overlap are divided equally between the covering FOVs.  This
    makes the sum of the three FOV gains exactly equal to the gain obtained by
    applying the arithmetic-mean DTCF in overlap rows.
    """
    image = np.asarray(primary_image, dtype=float)
    coverage = np.asarray(coverage_count, dtype=int)
    if image.ndim != 2 or coverage.shape != (image.shape[0],):
        raise ValueError("coverage_count must contain one value per image row")
    if len(mapped_fovs) != len(dtcf_values):
        raise ValueError("One DTCF is required for every FOV")
    total_observed = float(np.sum(image[crop_top:crop_bottom, :]))
    if total_observed <= 0.0:
        raise ValueError("Primary counts must be positive")

    output: list[dict[str, float | int]] = []
    for mapped, dtcf in zip(mapped_fovs, dtcf_values):
        top = int(mapped["row_top"])
        bottom = int(mapped["row_bottom"])
        row_coverage = coverage[top:bottom]
        if np.any(row_coverage <= 0):
            raise ValueError("A mapped FOV row has no coverage")
        assigned_counts = float(
            np.sum(
                image[top:bottom, :]
                / row_coverage[:, None].astype(float)
            )
        )
        factor = float(dtcf)
        gain_counts = assigned_counts * (factor - 1.0)
        output.append(
            {
                "scan_index": int(mapped["fov"].scan_index),
                "dtcf": factor,
                "assigned_observed_counts": assigned_counts,
                "correction_gain_counts": gain_counts,
                "contribution_percent_total_observed": (
                    100.0 * gain_counts / total_observed
                ),
                "share_of_observed_counts_percent": (
                    100.0 * assigned_counts / total_observed
                ),
            }
        )
    return output


def overlap_rows(
    mapped_fovs: Sequence[Mapping[str, Any]], dtcf_values: Sequence[float]
) -> list[dict[str, Any]]:
    output = []
    for first, second in zip(mapped_fovs[:-1], mapped_fovs[1:]):
        first_fov: RawFOV = first["fov"]
        second_fov: RawFOV = second["fov"]
        inferior = max(
            first_fov.inferior_coordinate_mm, second_fov.inferior_coordinate_mm
        )
        superior = min(
            first_fov.superior_coordinate_mm, second_fov.superior_coordinate_mm
        )
        overlap_mm = max(0.0, superior - inferior)
        row_top = max(int(first["row_top"]), int(second["row_top"]))
        row_bottom = min(int(first["row_bottom"]), int(second["row_bottom"]))
        output.append(
            {
                "first_scan": first_fov.scan_index,
                "second_scan": second_fov.scan_index,
                "overlap_mm": overlap_mm,
                "overlap_percent_of_fov": 100.0
                * overlap_mm
                / min(
                    first_fov.longitudinal_dimension_mm,
                    second_fov.longitudinal_dimension_mm,
                ),
                "row_top": row_top,
                "row_bottom": row_bottom,
                "overlap_rows": max(0, row_bottom - row_top),
                "mean_dtcf": 0.5
                * (
                    float(dtcf_values[first_fov.scan_index - 1])
                    + float(dtcf_values[second_fov.scan_index - 1])
                ),
            }
        )
    return output


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def analyze_cycle(
    planar_dir: Path,
    qspect_dir: Path,
    patient_id: str,
    cycle_id: str,
    metadata_path: Path | None = DEFAULT_DTCF_METADATA_PATH,
) -> dict[str, Any]:
    scans = ac.sorted_planar_scans(Path(planar_dir))
    qspect_series = qspect_processing.load_qspect_study(Path(qspect_dir))
    matches = planar_qspect_profile_crop.resolve_profile_crop_matches(
        scans, qspect_series, align_pa_to_ap=True
    )
    external_records = load_external_dtcf_records(metadata_path)
    if not (len(scans) == len(qspect_series) == len(matches)):
        raise ValueError("Planar, Q/SPECT and crop timepoint counts differ")

    timepoints = []
    fov_table = []
    fov_contribution_table = []
    overlap_table = []
    count_correction_table = []
    qc_table = []
    for scan, qspect, match in zip(scans, qspect_series, matches):
        date = normalize_study_date(qspect.get("study_date"))
        label = str(qspect["label"])
        record = resolve_dtcf_record(qspect, patient_id, external_records)
        if record is None:
            qc_table.append(
                {
                    "patient_id": normalize_patient_id(patient_id),
                    "cycle_id": cycle_id,
                    "timepoint": label,
                    "study_date": date,
                    "status": "missing_dtcf",
                    "detail": "No matching DICOM ImageComments or external patient/date record",
                }
            )
            continue
        try:
            raw_dirs = discover_raw_fov_series(Path(qspect_dir), date)
        except ValueError as error:
            qc_table.append(
                {
                    "patient_id": normalize_patient_id(patient_id),
                    "cycle_id": cycle_id,
                    "timepoint": label,
                    "study_date": date,
                    "status": "ambiguous_raw_fov",
                    "detail": str(error),
                }
            )
            continue
        missing_scans = sorted({1, 2, 3} - set(raw_dirs))
        if missing_scans:
            qc_table.append(
                {
                    "patient_id": normalize_patient_id(patient_id),
                    "cycle_id": cycle_id,
                    "timepoint": label,
                    "study_date": date,
                    "status": "missing_raw_fov",
                    "detail": f"Missing raw scans: {missing_scans}",
                }
            )
            continue
        try:
            fovs = [read_raw_fov(raw_dirs[index], index) for index in (1, 2, 3)]
        except ValueError as error:
            qc_table.append(
                {
                    "patient_id": normalize_patient_id(patient_id),
                    "cycle_id": cycle_id,
                    "timepoint": label,
                    "study_date": date,
                    "status": "invalid_raw_fov_geometry",
                    "detail": str(error),
                }
            )
            continue
        if len(record.dtcf_values) != 3:
            qc_table.append(
                {
                    "patient_id": normalize_patient_id(patient_id),
                    "cycle_id": cycle_id,
                    "timepoint": label,
                    "study_date": date,
                    "status": "invalid_dtcf_count",
                    "detail": f"Expected 3 values, got {record.dtcf_values}",
                }
            )
            continue
        if record.wsc_values and len(record.wsc_values) != 3:
            qc_table.append(
                {
                    "patient_id": normalize_patient_id(patient_id),
                    "cycle_id": cycle_id,
                    "timepoint": label,
                    "study_date": date,
                    "status": "invalid_wsc_count",
                    "detail": f"Expected 3 values, got {record.wsc_values}",
                }
            )
            continue

        planar_image = np.asarray(match["planar_image"], dtype=float)
        qspect_image = np.asarray(match["qspect_image"], dtype=float)
        crop_top = int(match["crop_top"])
        crop_bottom = int(match["crop_bottom"])
        mapped = map_fovs_to_planar_rows(
            fovs, crop_top, crop_bottom, planar_image.shape[0]
        )
        factors, coverage = build_dtcf_row_map(
            mapped,
            record.dtcf_values,
            planar_image.shape[0],
            crop_top,
            crop_bottom,
        )
        overlaps = overlap_rows(mapped, record.dtcf_values)
        count_metrics = count_correction_metrics(
            planar_image, factors, crop_top, crop_bottom
        )
        fov_contributions = fov_count_correction_contributions(
            planar_image,
            mapped,
            record.dtcf_values,
            coverage,
            crop_top,
            crop_bottom,
        )
        contribution_by_scan = {
            int(row["scan_index"]): row for row in fov_contributions
        }
        timepoints.append(
            {
                "label": label,
                "study_date": date,
                "qspect_acquisition_datetime": qspect.get("acquisition_datetime"),
                "planar_image": planar_image,
                "qspect_image": qspect_image,
                "crop_top": crop_top,
                "crop_bottom": crop_bottom,
                "mapped_fovs": mapped,
                "row_factors": factors,
                "coverage_count": coverage,
                "dtcf_source": record.source,
                "dtcf_values": record.dtcf_values,
                "wsc_values": record.wsc_values,
                "fov_contributions": fov_contributions,
                **count_metrics,
            }
        )
        count_correction_table.append(
            {
                "patient_id": normalize_patient_id(patient_id),
                "cycle_id": cycle_id,
                "timepoint": label,
                "study_date": date,
                **count_metrics,
            }
        )
        for mapped_row, dtcf, wsc in zip(
            mapped,
            record.dtcf_values,
            record.wsc_values or (np.nan, np.nan, np.nan),
        ):
            fov: RawFOV = mapped_row["fov"]
            contribution = contribution_by_scan[fov.scan_index]
            fov_table.append(
                {
                    "patient_id": normalize_patient_id(patient_id),
                    "cycle_id": cycle_id,
                    "timepoint": label,
                    "study_date": date,
                    "scan_index": fov.scan_index,
                    "anatomical_order": FOV_LABELS[fov.scan_index],
                    "dtcf": float(dtcf),
                    "wsc": float(wsc),
                    "acquisition_time": fov.acquisition_time,
                    "image_position_patient": "\\".join(
                        f"{value:.6f}" for value in fov.position_mm
                    ),
                    "image_orientation_patient": "\\".join(
                        f"{value:.9f}" for value in fov.image_orientation_patient
                    ),
                    "field_of_view_shape": fov.field_of_view_shape,
                    "field_of_view_dimensions_mm": "\\".join(
                        f"{value:.3f}" for value in fov.field_of_view_dimensions_mm
                    ),
                    "longitudinal_direction": "\\".join(
                        f"{value:.6f}" for value in fov.longitudinal_direction
                    ),
                    "fov_dimension_mm": fov.longitudinal_dimension_mm,
                    "inferior_coordinate_mm": fov.inferior_coordinate_mm,
                    "superior_coordinate_mm": fov.superior_coordinate_mm,
                    "planar_row_top": mapped_row["row_top"],
                    "planar_row_bottom": mapped_row["row_bottom"],
                    "crop_top": crop_top,
                    "crop_bottom": crop_bottom,
                    "raw_union_length_mm": mapped_row["raw_union_length_mm"],
                    "frame_of_reference_uid": fov.frame_of_reference_uid,
                    "dtcf_source": record.source,
                    "series_dir": str(fov.series_dir),
                    **{
                        key: value
                        for key, value in contribution.items()
                        if key != "scan_index"
                    },
                }
            )
            fov_contribution_table.append(
                {
                    "patient_id": normalize_patient_id(patient_id),
                    "cycle_id": cycle_id,
                    "timepoint": label,
                    "study_date": date,
                    **contribution,
                }
            )
        for overlap in overlaps:
            overlap_table.append(
                {
                    "patient_id": normalize_patient_id(patient_id),
                    "cycle_id": cycle_id,
                    "timepoint": label,
                    "study_date": date,
                    **overlap,
                }
            )
        qc_table.append(
            {
                "patient_id": normalize_patient_id(patient_id),
                "cycle_id": cycle_id,
                "timepoint": label,
                "study_date": date,
                "status": "complete",
                "detail": record.source,
            }
        )
    return {
        "patient_id": normalize_patient_id(patient_id),
        "cycle_id": cycle_id,
        "timepoints": timepoints,
        "fov_table": fov_table,
        "fov_contribution_table": fov_contribution_table,
        "overlap_table": overlap_table,
        "count_correction_table": count_correction_table,
        "qc_table": qc_table,
        "metadata_path": None if metadata_path is None else str(metadata_path),
        "injected_activity_mbq": injected_activity_for_cycle(patient_id, cycle_id),
    }


def plot_fov_regions(result: Mapping[str, Any], output_path: Path = REGION_FIGURE_PATH) -> Path:
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No complete timepoint is available for the FOV figure")
    ncols = 2 if len(rows) <= 4 else 3
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.8 * ncols, 6.3 * nrows), squeeze=False
    )
    for ax, row in zip(axes.ravel(), rows):
        image = np.asarray(row["planar_image"], dtype=float)
        positive = image[image > 0.0]
        vmax = 1.0 if positive.size == 0 else float(np.percentile(positive, 99.5))
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=vmax, aspect="auto")
        for mapped in row["mapped_fovs"]:
            index = mapped["fov"].scan_index
            ax.axhspan(
                mapped["row_top"],
                mapped["row_bottom"],
                facecolor=FOV_COLORS[index],
                alpha=0.26,
                linewidth=1.3,
                edgecolor=FOV_COLORS[index],
            )
        ax.axhline(row["crop_top"], color="white", linewidth=1.4, linestyle="--")
        ax.axhline(row["crop_bottom"], color="white", linewidth=1.4, linestyle="--")
        ax.set_title(f"{row['label']} — {row['study_date']}", fontsize=13)
        ax.set_xticks([])
        ax.set_ylabel("Ligne planaire", fontsize=11)
    for ax in axes.ravel()[len(rows) :]:
        ax.axis("off")
    legend = [
        Patch(facecolor=FOV_COLORS[index], alpha=0.35, label=FOV_LABELS[index])
        for index in (1, 2, 3)
    ]
    legend.append(
        Patch(
            facecolor="none",
            edgecolor="#333333",
            linestyle="--",
            label="Limites du crop",
        )
    )
    fig.suptitle(
        "Correspondance des FOV SPECT sur l’image planaire",
        fontsize=17,
        fontweight="bold",
        y=0.995,
    )
    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _activity_display_vmax(image: np.ndarray) -> float:
    positive = np.asarray(image, dtype=float)
    positive = positive[np.isfinite(positive) & (positive > 0.0)]
    return 1.0 if positive.size == 0 else float(np.percentile(positive, 99.5))


def _overlay_fov_bands(
    axis: plt.Axes, mapped_fovs: Sequence[Mapping[str, Any]]
) -> None:
    # ``axhspan`` participates in Matplotlib autoscaling and otherwise adds a
    # vertical margin beyond the image extent.  Preserve the limits established
    # by ``imshow`` so the overlay cannot create a misleading white strip above
    # or below the displayed anatomy.
    image_limits = axis.get_ylim()
    for mapped in mapped_fovs:
        index = mapped["fov"].scan_index
        axis.axhspan(
            float(mapped["row_top_float"]),
            float(mapped["row_bottom_float"]),
            facecolor=FOV_COLORS[index],
            alpha=0.25,
            linewidth=1.5,
            edgecolor=FOV_COLORS[index],
        )
    axis.set_ylim(image_limits)


def _fov_legend() -> list[Patch]:
    return [
        Patch(facecolor=FOV_COLORS[index], alpha=0.35, label=FOV_LABELS[index])
        for index in (1, 2, 3)
    ]


def plot_fov_regions_on_qspect(
    result: Mapping[str, Any],
    output_path: Path = QSPECT_REGION_FIGURE_PATH,
) -> Path:
    """Show the same FOV partition on the cropped Q/SPECT coverage."""
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No complete timepoint is available for the Q/SPECT figure")
    ncols = 2 if len(rows) <= 4 else 3
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 6.6 * nrows), squeeze=False
    )
    for axis, row in zip(axes.ravel(), rows):
        image = np.asarray(row["qspect_image"], dtype=float)
        mapped = remap_fov_rows_to_image(
            row["mapped_fovs"],
            int(row["crop_top"]),
            int(row["crop_bottom"]),
            image.shape[0],
        )
        axis.imshow(
            image,
            cmap="magma",
            vmin=0.0,
            vmax=_activity_display_vmax(image),
            aspect="auto",
        )
        _overlay_fov_bands(axis, mapped)
        axis.set_title(f"{row['label']} — {row['study_date']}", fontsize=16, fontweight="bold")
        axis.set_xticks([])
        axis.tick_params(axis="y", labelsize=12)
        axis.set_ylabel("Ligne Q/SPECT", fontsize=14)
    for axis in axes.ravel()[len(rows) :]:
        axis.axis("off")
    fig.suptitle(
        "Correspondance des FOV sur la projection Q/SPECT",
        fontsize=21,
        fontweight="bold",
        y=0.995,
    )
    fig.legend(
        handles=_fov_legend(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_planar_qspect_fov_comparison(
    result: Mapping[str, Any],
    output_path: Path = SIDE_BY_SIDE_FIGURE_PATH,
) -> Path:
    """Compare cropped planar and Q/SPECT images with identical FOV bands."""
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No complete timepoint is available for comparison")
    fig, axes = plt.subplots(
        len(rows),
        2,
        figsize=(10.5, max(6.4, 5.0 * len(rows))),
        squeeze=False,
    )
    for row_index, row in enumerate(rows):
        crop_top = int(row["crop_top"])
        crop_bottom = int(row["crop_bottom"])
        planar_crop = np.asarray(row["planar_image"], dtype=float)[
            crop_top:crop_bottom, :
        ]
        qspect_image = np.asarray(row["qspect_image"], dtype=float)
        planar_mapped = remap_fov_rows_to_image(
            row["mapped_fovs"], crop_top, crop_bottom, planar_crop.shape[0]
        )
        qspect_mapped = remap_fov_rows_to_image(
            row["mapped_fovs"], crop_top, crop_bottom, qspect_image.shape[0]
        )
        for axis, image, mapped, panel_title in (
            (axes[row_index, 0], planar_crop, planar_mapped, "Planaire croppé"),
            (axes[row_index, 1], qspect_image, qspect_mapped, "Q/SPECT croppé"),
        ):
            axis.imshow(
                image,
                cmap="magma",
                vmin=0.0,
                vmax=_activity_display_vmax(image),
                aspect="auto",
            )
            _overlay_fov_bands(axis, mapped)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(
                f"{panel_title} — {row['label']}",
                fontsize=16,
                fontweight="bold",
            )
    fig.suptitle(
        "Contrôle visuel des FOV sur le planaire et le Q/SPECT",
        fontsize=21,
        fontweight="bold",
        y=0.997,
    )
    fig.legend(
        handles=_fov_legend(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_dtcf_profiles(result: Mapping[str, Any], output_path: Path = DTCF_FIGURE_PATH) -> Path:
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No complete timepoint is available for the DTCF figure")
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, max(3.0, 2.6 * len(rows))), squeeze=False)
    for ax, row in zip(axes.ravel(), rows):
        factors = np.asarray(row["row_factors"], dtype=float)
        indices = np.arange(factors.size)
        valid = np.isfinite(factors)
        ax.step(indices[valid], factors[valid], where="mid", color="#333333", linewidth=2.0)
        overlap = np.asarray(row["coverage_count"]) > 1
        if np.any(overlap):
            ax.scatter(indices[overlap], factors[overlap], s=12, color="#CC79A7", label="Chevauchement: moyenne")
        for mapped in row["mapped_fovs"]:
            index = mapped["fov"].scan_index
            ax.axvspan(mapped["row_top"], mapped["row_bottom"], color=FOV_COLORS[index], alpha=0.10)
        ax.set_ylabel(f"{row['label']}\nDTCF", fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if np.any(overlap):
            ax.legend(frameon=False, loc="upper right", fontsize=9)
    axes[-1, 0].set_xlabel("Ligne de l’image planaire", fontsize=12)
    fig.suptitle("Facteur DTCF attribué à chaque ligne du crop", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_count_correction(
    result: Mapping[str, Any],
    output_path: Path = COUNT_CORRECTION_FIGURE_PATH,
) -> Path:
    rows = list(result["count_correction_table"])
    if not rows:
        raise ValueError("No complete timepoint is available for count correction")
    values = np.asarray([row["count_increase_percent"] for row in rows], dtype=float)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(7.0, 1.35 * len(rows)), 5.2))
    bars = ax.bar(x, values, color="#0072B2", edgecolor="#333333", linewidth=0.8)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value,
            f"+{value:.2f} %",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.axhline(float(np.mean(values)), color="#D55E00", linestyle="--", linewidth=1.8,
               label=f"Moyenne = +{np.mean(values):.2f} %")
    ax.set_xticks(x, [row["timepoint"] for row in rows])
    ax.set_ylabel("Augmentation des comptes primaires (%)", fontsize=12)
    ax.set_title("Effet de la correction DTCF par FOV", fontsize=16, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(frameon=False, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_fov_count_contributions(
    result: Mapping[str, Any],
    output_path: Path = FOV_CONTRIBUTION_FIGURE_PATH,
) -> Path:
    """Show the three additive FOV contributions for every timepoint."""
    rows = list(result["fov_contribution_table"])
    timepoints = [row["timepoint"] for row in result["count_correction_table"]]
    if not rows or not timepoints:
        raise ValueError("No FOV contribution is available")
    x = np.arange(len(timepoints), dtype=float)
    width = 0.24
    fig, axis = plt.subplots(figsize=(max(8.5, 1.7 * len(timepoints)), 6.0))
    for offset_index, scan_index in enumerate((1, 2, 3)):
        lookup = {
            str(row["timepoint"]): float(row["contribution_percent_total_observed"])
            for row in rows
            if int(row["scan_index"]) == scan_index
        }
        values = np.asarray([lookup[label] for label in timepoints], dtype=float)
        positions = x + (offset_index - 1) * width
        bars = axis.bar(
            positions,
            values,
            width=width,
            color=FOV_COLORS[scan_index],
            edgecolor="#333333",
            linewidth=0.7,
            label=FOV_LABELS[scan_index],
        )
        axis.bar_label(
            bars,
            labels=[f"{value:.2f} %" for value in values],
            padding=3,
            fontsize=11,
        )
    axis.set_xticks(x, timepoints, fontsize=13)
    axis.tick_params(axis="y", labelsize=13)
    axis.set_ylabel(
        "Contribution à l’augmentation des comptes du crop (%)", fontsize=15
    )
    axis.set_title(
        "Contribution de chaque FOV à la correction du temps mort",
        fontsize=21,
        fontweight="bold",
    )
    axis.grid(axis="y", linestyle="--", alpha=0.25)
    axis.legend(frameon=False, fontsize=12, ncol=3, loc="upper center")
    axis.spines[["top", "right"]].set_visible(False)
    maximum = max(float(row["contribution_percent_total_observed"]) for row in rows)
    axis.set_ylim(0.0, max(0.5, maximum * 1.32))
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def collect_shared_dtcf_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect current per-cycle outputs without reprocessing DICOM images."""
    count_rows: list[dict[str, Any]] = []
    fov_rows: list[dict[str, Any]] = []
    for dataset in study_layout.discover_cycles():
        cycle_dir = figure_layout.patient_cycle_dir(
            __file__, dataset.patient, dataset.cycle
        )
        counts = _read_csv_rows(cycle_dir / COUNT_CORRECTION_TABLE_PATH.name)
        fovs = _read_csv_rows(cycle_dir / FOV_CONTRIBUTION_TABLE_PATH.name)
        if not counts or not fovs:
            continue
        activity_mbq = injected_activity_for_cycle(dataset.patient, dataset.cycle)
        common = {
            "patient_id": normalize_patient_id(dataset.patient),
            "cycle_id": dataset.cycle,
            "cycle_label": cycle_display_label(dataset.patient, dataset.cycle),
            "injected_activity_mbq": activity_mbq,
        }
        for row in counts:
            count_rows.append(
                {
                    **common,
                    "timepoint": str(row["timepoint"]),
                    "study_date": str(row["study_date"]),
                    "effective_count_dtcf": float(row["effective_count_dtcf"]),
                    "count_increase_percent": float(row["count_increase_percent"]),
                }
            )
        for row in fovs:
            fov_rows.append(
                {
                    **common,
                    "timepoint": str(row["timepoint"]),
                    "study_date": str(row["study_date"]),
                    "scan_index": int(row["scan_index"]),
                    "dtcf": float(row["dtcf"]),
                    "contribution_percent_total_observed": float(
                        row["contribution_percent_total_observed"]
                    ),
                    "share_of_observed_counts_percent": float(
                        row["share_of_observed_counts_percent"]
                    ),
                }
            )
    return count_rows, fov_rows


def _cycle_groups(rows: Sequence[Mapping[str, Any]]) -> list[tuple[tuple[str, str], list[Mapping[str, Any]]]]:
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row["patient_id"]), str(row["cycle_id"]))
        groups.setdefault(key, []).append(row)
    return [
        (key, groups[key])
        for key in sorted(
            groups,
            key=lambda item: figure_layout.patient_cycle_sort_key(*item),
        )
    ]


def plot_shared_count_effect(
    count_rows: Sequence[Mapping[str, Any]],
    output_path: Path = SHARED_EFFECT_FIGURE_PATH,
) -> Path:
    groups = _cycle_groups(count_rows)
    if not groups:
        raise ValueError("No per-cycle DTCF count table is available")
    fig, axis = plt.subplots(figsize=(15.5, 7.0))
    tick_positions: list[float] = []
    tick_labels: list[str] = []
    cursor = 0.0
    maximum = max(float(row["count_increase_percent"]) for row in count_rows)
    for group_index, (key, rows) in enumerate(groups):
        positions = np.arange(len(rows), dtype=float) + cursor
        values = np.asarray(
            [float(row["count_increase_percent"]) for row in rows], dtype=float
        )
        activity = float(rows[0]["injected_activity_mbq"])
        activity_label = (
            "activité inconnue"
            if not np.isfinite(activity)
            else f"{activity / 1000.0:.2f} GBq"
        )
        bars = axis.bar(
            positions,
            values,
            width=0.72,
            color=CYCLE_COLORS.get(key, "#777777"),
            edgecolor="#333333",
            linewidth=0.7,
            label=f"{rows[0]['cycle_label']} ({activity_label})",
        )
        axis.bar_label(
            bars,
            labels=[f"+{value:.2f} %" for value in values],
            padding=3,
            fontsize=11,
            fontweight="bold",
        )
        tick_positions.extend(positions.tolist())
        tick_labels.extend(str(row["timepoint"]) for row in rows)
        if group_index < len(groups) - 1:
            axis.axvline(positions[-1] + 0.85, color="#BBBBBB", linewidth=0.8)
        cursor = float(positions[-1] + 1.7)
    axis.set_xticks(tick_positions, tick_labels, fontsize=12)
    axis.tick_params(axis="y", labelsize=13)
    axis.set_ylabel("Augmentation des comptes primaires du crop (%)", fontsize=15)
    axis.set_title(
        "Effet du DTCF selon le patient, le cycle et le timepoint",
        fontsize=21,
        fontweight="bold",
    )
    axis.set_ylim(0.0, max(0.5, maximum * 1.28))
    axis.grid(axis="y", linestyle="--", alpha=0.25)
    axis.legend(frameon=False, fontsize=11, ncol=2, loc="upper right")
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_shared_factor_table(
    count_rows: Sequence[Mapping[str, Any]],
    fov_rows: Sequence[Mapping[str, Any]],
    output_path: Path = SHARED_FACTOR_TABLE_FIGURE_PATH,
) -> Path:
    if not count_rows or not fov_rows:
        raise ValueError("No DTCF table is available")
    count_lookup = {
        (row["patient_id"], row["cycle_id"], row["timepoint"]): row
        for row in count_rows
    }
    fov_lookup = {
        (row["patient_id"], row["cycle_id"], row["timepoint"], int(row["scan_index"])): row
        for row in fov_rows
    }
    table_rows: list[list[str]] = []
    row_colors: list[str] = []
    previous_key: tuple[str, str] | None = None
    for key, cycle_rows in _cycle_groups(count_rows):
        for row in cycle_rows:
            activity = float(row["injected_activity_mbq"])
            cycle_text = str(row["cycle_label"]) if key != previous_key else ""
            activity_text = (
                f"{activity / 1000.0:.2f}" if key != previous_key and np.isfinite(activity) else ""
            )
            lookup_key = (key[0], key[1], row["timepoint"])
            table_rows.append(
                [
                    cycle_text,
                    str(row["timepoint"]),
                    activity_text,
                    *[
                        f"{float(fov_lookup[(*lookup_key, scan)]['dtcf']):.3f}"
                        for scan in (1, 2, 3)
                    ],
                    f"{float(count_lookup[lookup_key]['effective_count_dtcf']):.3f}",
                ]
            )
            row_colors.append(CYCLE_COLORS.get(key, "#777777"))
            previous_key = key
    figure_height = max(6.5, 0.46 * len(table_rows) + 1.4)
    fig, axis = plt.subplots(figsize=(15.0, figure_height))
    axis.axis("off")
    table = axis.table(
        cellText=table_rows,
        colLabels=[
            "Patient–cycle",
            "Jour",
            "Activité injectée\n(GBq)",
            "Scan 1\nsupérieur",
            "Scan 2\ncentral",
            "Scan 3\ninférieur",
            "DTCF effectif\npondéré par les comptes",
        ],
        cellLoc="center",
        colLoc="center",
        bbox=[0.0, 0.0, 1.0, 0.90],
        colWidths=[0.23, 0.08, 0.13, 0.12, 0.12, 0.12, 0.20],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.0, 1.65)
    for column in range(7):
        cell = table[(0, column)]
        cell.set_facecolor("#E6E6E6")
        cell.set_text_props(weight="bold", color="#111111")
    for row_index, color in enumerate(row_colors, start=1):
        table[(row_index, 0)].set_facecolor(color)
        table[(row_index, 0)].set_text_props(color="white", weight="bold")
        for column in range(1, 7):
            table[(row_index, column)].set_facecolor("#F8F8F8")
    axis.set_title(
        "Facteurs DTCF par FOV et par timepoint",
        fontsize=21,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_shared_fov_contributions(
    fov_rows: Sequence[Mapping[str, Any]],
    output_path: Path = SHARED_FOV_CONTRIBUTION_FIGURE_PATH,
) -> Path:
    groups = _cycle_groups(fov_rows)
    if not groups:
        raise ValueError("No FOV contribution table is available")
    ncols = 3
    nrows = int(np.ceil(len(groups) / ncols))
    maximum = max(
        float(row["contribution_percent_total_observed"]) for row in fov_rows
    )
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(14.5, 4.8 * nrows), squeeze=False
    )
    for axis, (key, rows) in zip(axes.ravel(), groups):
        timepoints = list(dict.fromkeys(str(row["timepoint"]) for row in rows))
        x = np.arange(len(timepoints), dtype=float)
        width = 0.24
        for offset_index, scan_index in enumerate((1, 2, 3)):
            lookup = {
                str(row["timepoint"]): float(row["contribution_percent_total_observed"])
                for row in rows
                if int(row["scan_index"]) == scan_index
            }
            values = np.asarray([lookup[label] for label in timepoints], dtype=float)
            bars = axis.bar(
                x + (offset_index - 1) * width,
                values,
                width=width,
                color=FOV_COLORS[scan_index],
                edgecolor="#333333",
                linewidth=0.6,
                label=FOV_LABELS[scan_index],
            )
            axis.bar_label(
                bars,
                labels=[f"{value:.2f}" for value in values],
                padding=2,
                fontsize=10,
            )
        axis.set_xticks(x, timepoints, fontsize=12)
        axis.tick_params(axis="y", labelsize=12)
        axis.set_ylim(0.0, max(0.5, maximum * 1.35))
        axis.set_title(str(rows[0]["cycle_label"]), fontsize=17, fontweight="bold")
        axis.set_ylabel("Contribution (%)", fontsize=14)
        axis.grid(axis="y", linestyle="--", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.ravel()[len(groups) :]:
        axis.axis("off")
    fig.suptitle(
        "Contribution de chaque FOV à la correction du temps mort",
        fontsize=21,
        fontweight="bold",
    )
    fig.legend(
        handles=_fov_legend(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def build_global_fov_comparison_rows(
    count_rows: Sequence[Mapping[str, Any]],
    global_csv_path: Path = GLOBAL_DEAD_TIME_CSV_PATH,
) -> list[dict[str, Any]]:
    """Pair the published-tau global DTCF with the effective FOV DTCF.

    Pairing is performed by patient, cycle, and acquisition date.  The date is
    preferable to the displayed day label because some cycles begin at Day1
    clinically even though the first available planar acquisition is labelled
    J0 in the global monitoring report.
    """
    global_rows = _read_csv_rows(global_csv_path)
    lookup: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for row in global_rows:
        study_date = str(row.get("datetime", ""))[:10].replace("-", "")
        key = (
            normalize_patient_id(str(row.get("patient", ""))),
            str(row.get("cycle", "")),
            study_date,
        )
        if key in lookup:
            raise ValueError(f"Global DTCF duplicated for {key}")
        lookup[key] = row

    output: list[dict[str, Any]] = []
    for source in count_rows:
        key = (
            normalize_patient_id(str(source["patient_id"])),
            str(source["cycle_id"]),
            str(source["study_date"]),
        )
        global_row = lookup.get(key)
        if global_row is None:
            continue
        global_dtcf = float(global_row["dtcf"])
        fov_dtcf = float(source["effective_count_dtcf"])
        output.append(
            {
                "patient_id": key[0],
                "cycle_id": key[1],
                "cycle_label": str(source["cycle_label"]),
                "timepoint": str(source["timepoint"]),
                "study_date": key[2],
                "global_rwo_mean_cps": float(global_row["rwo_mean_cps"]),
                "global_dtcf_tau_0_632_us": global_dtcf,
                "fov_effective_count_dtcf": fov_dtcf,
                "global_count_increase_percent": 100.0 * (global_dtcf - 1.0),
                "fov_count_increase_percent": 100.0 * (fov_dtcf - 1.0),
                "fov_minus_global_percentage_points": 100.0
                * (fov_dtcf - global_dtcf),
                "fov_vs_global_relative_difference_percent": 100.0
                * (fov_dtcf / global_dtcf - 1.0),
                "global_estimated_observed_loss_percent": 100.0
                * (1.0 - 1.0 / global_dtcf),
                "fov_estimated_observed_loss_percent": 100.0
                * (1.0 - 1.0 / fov_dtcf),
            }
        )
    return output


def plot_global_fov_comparison(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path = SHARED_GLOBAL_COMPARISON_FIGURE_PATH,
) -> Path:
    """Compare the global published-tau correction with spatial FOV DTCFs."""
    groups = _cycle_groups(rows)
    if not groups:
        raise ValueError("No paired global/FOV DTCF values are available")

    positions: list[float] = []
    labels: list[str] = []
    centers: list[tuple[float, str]] = []
    separators: list[float] = []
    global_values: list[float] = []
    fov_values: list[float] = []
    fov_colors: list[str] = []
    cursor = 0.0
    for group_index, (key, group_rows) in enumerate(groups):
        group_positions: list[float] = []
        for row in group_rows:
            positions.append(cursor)
            group_positions.append(cursor)
            labels.append(str(row["timepoint"]))
            global_values.append(float(row["global_count_increase_percent"]))
            fov_values.append(float(row["fov_count_increase_percent"]))
            fov_colors.append(CYCLE_COLORS.get(key, "#777777"))
            cursor += 1.0
        centers.append((float(np.mean(group_positions)), str(group_rows[0]["cycle_label"])))
        cursor += 0.9
        if group_index < len(groups) - 1:
            separators.append(cursor - 0.45)

    x = np.asarray(positions, dtype=float)
    global_array = np.asarray(global_values, dtype=float)
    fov_array = np.asarray(fov_values, dtype=float)
    width = 0.36
    maximum = float(max(np.max(global_array), np.max(fov_array)))

    fig, axis = plt.subplots(figsize=(17.0, 7.2), facecolor="white")
    global_bars = axis.bar(
        x - width / 2.0,
        global_array,
        width=width,
        color="#BDBDBD",
        edgecolor="#333333",
        linewidth=0.7,
        label="DTCF global (4 fenêtres, τ = 0,632 µs)",
    )
    fov_bars = axis.bar(
        x + width / 2.0,
        fov_array,
        width=width,
        color=fov_colors,
        edgecolor="#333333",
        linewidth=0.7,
        label="DTCF par FOV (effectif, pondéré par les comptes)",
    )
    axis.bar_label(
        global_bars,
        labels=[f"{value:.2f}" for value in global_array],
        padding=2,
        fontsize=9,
        rotation=90,
    )
    axis.bar_label(
        fov_bars,
        labels=[f"{value:.2f}" for value in fov_array],
        padding=2,
        fontsize=9,
        rotation=90,
        fontweight="bold",
    )
    axis.set_xticks(x, labels, fontsize=12)
    axis.tick_params(axis="y", labelsize=13)
    axis.set_ylabel("Augmentation estimée des comptes primaires (%)", fontsize=15)
    axis.set_title(
        "Correction du temps mort : facteur global et facteurs par FOV",
        fontsize=21,
        fontweight="bold",
        pad=18,
    )
    axis.set_ylim(0.0, max(0.6, maximum * 1.35))
    axis.grid(axis="y", linestyle="--", alpha=0.25)
    for center, label in centers:
        axis.text(
            center,
            -0.16,
            label,
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=12,
            fontweight="bold",
        )
    for separator in separators:
        axis.axvline(separator, color="#BBBBBB", linewidth=0.8)
    axis.legend(frameon=False, fontsize=12, loc="upper right")
    axis.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.23)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def build_four_method_rows(
    global_fov_rows: Sequence[Mapping[str, Any]],
    fov_rows: Sequence[Mapping[str, Any]],
    pixel_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Join by patient, cycle and acquisition date, with the original FOV gain as a cross-check."""
    def key(row: Mapping[str, Any]) -> tuple[str, str, str]:
        return normalize_patient_id(row["patient_id"]), str(row["cycle_id"]), str(row["study_date"])

    def index(rows, field):
        indexed = {}
        for row in rows:
            row_key = (*key(row), str(row[field]))
            if row_key in indexed:
                raise ValueError(f"Duplicate DTCF result for {row_key}")
            indexed[row_key] = row
        return indexed

    fovs = index(fov_rows, "scan_index")
    pixels = index(pixel_rows, "method")
    output = []
    seen = set()
    for row in global_fov_rows:
        acquisition = key(row)
        if acquisition in seen:
            raise ValueError(f"Duplicate global/FOV DTCF for {acquisition}")
        seen.add(acquisition)
        variants = [pixels.get((*acquisition, name)) for name in ("continu", "pic", "plancher")]
        scans = [fovs.get((*acquisition, str(i))) for i in (1, 2, 3)]
        if any(item is None for item in (*variants, *scans)):
            continue
        fov_gain = float(row["fov_count_increase_percent"])
        if not all(np.isclose(float(item["gain_siemens_pct"]), fov_gain, atol=1e-6, rtol=0)
                   and np.isclose(float(item["observed_counts"]), float(variants[0]["observed_counts"]))
                   for item in variants):
            raise ValueError(f"FOV gain or planar reference mismatch for {acquisition}")
        output.append({
            **row,
            **{f"scan{i}_dtcf": float(item["dtcf"]) for i, item in enumerate(scans, 1)},
            "pixel_continu_count_increase_percent": float(variants[0]["gain_pixel_pct"]),
            "pixel_deux_zones_count_increase_percent": float(variants[1]["gain_pixel_pct"]),
            "pixel_deux_zones_plancher_count_increase_percent": float(variants[2]["gain_pixel_pct"]),
            "pixel_deux_zones_variant": "pic",
        })
    return output


def _four_method_gain(row: Mapping[str, Any], method: str) -> float:
    return float(row[f"{method}_count_increase_percent"])


def _day_fr(row: Mapping[str, Any]) -> str:
    return str(row["timepoint"]).replace("Day", "J", 1)


def plot_four_method_comparison(rows: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    groups = _cycle_groups(rows)
    fig, axis = plt.subplots(figsize=(max(15, 0.8 * len(rows) + 2.5), 6.0))
    positions, labels = [], []
    cursor = 0.0
    width = 0.20
    for key, group_rows in groups:
        group_rows = sorted(group_rows, key=lambda row: row["study_date"])
        x = cursor + np.arange(len(group_rows), dtype=float)
        if cursor:
            axis.axvline(cursor - 0.9, color="#BBBBBB", linewidth=0.8)
        color = CYCLE_COLORS.get(key, "#777777")
        for i, (method, _, hatch) in enumerate(SHARED_METHOD_STYLES):
            face = ("#BDBDBD" if method == "global" else
                    color if method == "fov" else "white")
            axis.bar(
                x + (i - 1.5) * width,
                [_four_method_gain(row, method) for row in group_rows],
                width=width, color=face, edgecolor="#444444" if not hatch else color,
                hatch=hatch, linewidth=0.9, zorder=3,
            )
        positions.extend(x)
        labels.extend(_day_fr(row) for row in group_rows)
        axis.text(
            float(np.mean(x)), -0.16, group_rows[0]["cycle_label"],
            transform=axis.get_xaxis_transform(), ha="center", va="top",
            fontsize=12, fontweight="bold",
        )
        cursor = x[-1] + 1.8
    axis.set_xticks(positions, labels, fontsize=12)
    axis.set_ylabel("Gain de comptes après TEW (%)", fontsize=15)
    axis.tick_params(axis="y", labelsize=13)
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", linestyle="--", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Effet de quatre corrections du temps mort sur les comptes", fontsize=21, fontweight="bold")
    fig.legend(handles=[
        Patch(facecolor="#BDBDBD" if field == "global" else "#666666" if field == "fov" else "white",
              edgecolor="#444444", hatch=hatch, label=label)
        for field, label, hatch in SHARED_METHOD_STYLES
    ], loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=4, frameon=False, fontsize=12)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.81, bottom=0.23)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_four_method_table(rows: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    data, colors = [], []
    for key, group_rows in _cycle_groups(rows):
        for i, row in enumerate(sorted(group_rows, key=lambda row: row["study_date"])):
            data.append([
                row["cycle_label"] if i == 0 else "",
                _day_fr(row),
                *(f"{row[f'scan{scan}_dtcf']:.3f}".replace(".", ",") for scan in (1, 2, 3)),
                *(f"{1 + _four_method_gain(row, method) / 100:.4f}".replace(".", ",")
                  for method, _, _ in SHARED_METHOD_STYLES),
            ])
            colors.append(CYCLE_COLORS.get(key, "#777777"))
    return _draw_method_table(
        data, colors, output_path,
        headers=[
            "Patient–cycle", "Jour", "Scan 1\nsupérieur", "Scan 2\ncentral", "Scan 3\ninférieur",
            "Global", "Siemens par FOV\n(effectif)", "Pixel\ncontinu", "Pixel\ndeux zones",
        ],
        widths=[0.19, 0.06, 0.10, 0.10, 0.10, 0.09, 0.14, 0.11, 0.11],
        title="Facteurs DTCF par scan et par méthode",
    )


def _draw_method_table(
    data: list[list[str]], colors: list[str], output_path: Path, *,
    headers: list[str], widths: list[float], title: str,
) -> Path:
    fig, axis = plt.subplots(figsize=(14 if len(headers) == 6 else 15,
                                     max(4.0, 0.43 * len(data) + 1.15)))
    axis.axis("off")
    table = axis.table(
        cellText=data, colLabels=headers,
        cellLoc="center", colLoc="center", bbox=[0, 0, 1, 0.94],
        colWidths=widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (i, j), cell in table.get_celld().items():
        cell.set_linewidth(0.7)
        if i == 0:
            cell.set_facecolor("#E6E6E6")
            cell.set_text_props(weight="bold", color="#111111")
        elif j == 0:
            cell.set_facecolor(colors[i - 1])
            cell.set_text_props(weight="bold", color="white")
        else:
            cell.set_facecolor("#F8F8F8")
    axis.set_title(title, fontsize=21, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def build_method_fov_factor_rows(
    comparison_rows: Sequence[Mapping[str, Any]], pixel_root: Path,
) -> list[dict[str, Any]]:
    """Use the measured count-weighted pixel means, not the whole-crop gains."""
    output = []
    expected = {(scan, method) for scan in (1, 2, 3) for method in ("continu", "pic", "plancher")}
    for key, rows in _cycle_groups(comparison_rows):
        controls: dict[str, dict[tuple[int, str], Mapping[str, Any]]] = {}
        for row in _read_csv_rows(pixel_root / key[0] / key[1] / "controle_dtcf_par_fov.csv"):
            item = int(row["fov"]), row["method"]
            if item not in expected:
                continue
            date_controls = controls.setdefault(row["study_date"], {})
            if item in date_controls:
                raise ValueError(f"Duplicate pixel FOV control for {key}/{row['study_date']}/{item}")
            date_controls[item] = row
        for source in sorted(rows, key=lambda row: row["study_date"]):
            date = str(source["study_date"])
            date_controls = controls.get(date, {})
            if set(date_controls) != expected:
                continue
            for scan in (1, 2, 3):
                target = float(source[f"scan{scan}_dtcf"])
                factors = {}
                for method in ("continu", "pic", "plancher"):
                    control = date_controls[scan, method]
                    if not np.isclose(float(control["target_dtcf"]), target, atol=1e-7, rtol=0):
                        raise ValueError(f"Pixel FOV target mismatch for {key}/{date}/FOV {scan}")
                    factors[f"pixel_{method}_dtcf"] = float(control["recovered_dtcf"])
                output.append({
                    **{field: source[field] for field in ("patient_id", "cycle_id", "cycle_label", "study_date", "timepoint")},
                    "fov": scan,
                    "global_dtcf": float(source["global_dtcf_tau_0_632_us"]),
                    "siemens_target_dtcf": target,
                    **factors,
                })
    return output


def plot_method_fov_factor_table(rows: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    data, colors = [], []

    def factor_text(value: Any) -> str:
        return f"{float(value):.4f}".replace(".", ",")

    for key, group_rows in _cycle_groups(rows):
        acquisitions: dict[str, list[Mapping[str, Any]]] = {}
        for row in group_rows:
            acquisitions.setdefault(str(row["study_date"]), []).append(row)
        for i, date in enumerate(sorted(acquisitions)):
            scans = sorted(acquisitions[date], key=lambda row: int(row["fov"]))
            first = scans[0]
            data.append([
                first["cycle_label"] if i == 0 else "",
                _day_fr(first),
                factor_text(first["global_dtcf"]),
                *(" / ".join(factor_text(row[field]) for row in scans)
                  for field in ("siemens_target_dtcf", "pixel_continu_dtcf", "pixel_pic_dtcf")),
            ])
            colors.append(CYCLE_COLORS.get(key, "#777777"))
    return _draw_method_table(
        data, colors, output_path,
        headers=[
            "Patient–cycle", "Jour", "Global\n(3 FOV)", "Siemens · cible\nFOV 1 / 2 / 3",
            "Pixel · continu\nFOV 1 / 2 / 3", "Pixel · deux zones\nFOV 1 / 2 / 3",
        ],
        widths=[0.17, 0.05, 0.12, 0.22, 0.22, 0.22],
        title="Facteurs DTCF par FOV selon la méthode",
    )


def generate_four_method_outputs() -> list[Path]:
    rows = build_four_method_rows(
        _read_csv_rows(SHARED_GLOBAL_COMPARISON_CSV_PATH),
        _read_csv_rows(SHARED_FACTOR_TABLE_CSV_PATH),
        _read_csv_rows(PIXEL_COMPARISON_CSV_PATH),
    )
    if not rows:
        return []
    outputs = [
        _write_csv(SHARED_OUTPUT_DIR / "dtcf_comparaison_quatre_methodes.csv", rows),
        plot_four_method_comparison(rows, SHARED_OUTPUT_DIR / "04_dtcf_comparaison_quatre_methodes.png"),
        plot_four_method_table(rows, SHARED_OUTPUT_DIR / "02_dtcf_tableau_quatre_methodes.png"),
    ]
    fov_factors = build_method_fov_factor_rows(rows, PIXEL_COMPARISON_CSV_PATH.parent.parent / "pixel")
    if fov_factors:
        outputs.extend([
            _write_csv(SHARED_OUTPUT_DIR / "dtcf_par_fov_par_methode.csv", fov_factors),
            plot_method_fov_factor_table(fov_factors, SHARED_OUTPUT_DIR / "04_dtcf_par_fov_tableau_compact.png"),
        ])
    return outputs


def generate_shared_outputs() -> list[Path]:
    """Regenerate generalized figures and CSV tables from all current cycles."""
    count_rows, fov_rows = collect_shared_dtcf_rows()
    if not count_rows or not fov_rows:
        return []
    comparison_rows = build_global_fov_comparison_rows(count_rows)
    _write_csv(SHARED_FACTOR_TABLE_CSV_PATH, fov_rows)
    _write_csv(SHARED_CONTRIBUTION_CSV_PATH, fov_rows)
    _write_csv(SHARED_GLOBAL_COMPARISON_CSV_PATH, comparison_rows)
    outputs = [
        plot_shared_count_effect(count_rows),
        plot_shared_factor_table(count_rows, fov_rows),
        plot_shared_fov_contributions(fov_rows),
        plot_global_fov_comparison(comparison_rows),
        SHARED_FACTOR_TABLE_CSV_PATH,
        SHARED_CONTRIBUTION_CSV_PATH,
        SHARED_GLOBAL_COMPARISON_CSV_PATH,
    ]
    return outputs + generate_four_method_outputs()


def write_report(result: Mapping[str, Any], output_path: Path = REPORT_PATH) -> Path:
    overlaps = list(result["overlap_table"])
    overlap_values = [float(row["overlap_mm"]) for row in overlaps]
    overlap_percents = [float(row["overlap_percent_of_fov"]) for row in overlaps]
    count_rows = list(result["count_correction_table"])
    count_increases = [float(row["count_increase_percent"]) for row in count_rows]
    lines = [
        "CARTOGRAPHIE FOV ET DTCF SUR LE PLANAIRE",
        "==========================================",
        "",
        f"Patient: {result['patient_id']}",
        f"Cycle: {result['cycle_id']}",
        (
            f"Activité injectée: {result['injected_activity_mbq']:.1f} MBq"
            if np.isfinite(float(result["injected_activity_mbq"]))
            else "Activité injectée: non disponible"
        ),
        f"Source externe DTCF: {result['metadata_path']}",
        "",
        "Méthode",
        "-------",
        "1. Le crop planaire est obtenu avec la correspondance de profils Q/SPECT.",
        "2. Les limites relatives des Scan 1/2/3 proviennent des tags DICOM",
        "   DetectorInformationSequence, ImagePositionPatient,",
        "   ImageOrientationPatient et FieldOfViewDimensions.",
        "3. L'union physique des trois FOV est ramenée sur toute la hauteur du crop.",
        "4. Chaque ligne reçoit le DTCF du FOV qui la couvre.",
        "5. Dans un chevauchement, le facteur est la moyenne arithmétique des deux DTCF.",
        "6. Hors du crop, le facteur demeure indéfini; aucune extrapolation n'est appliquée.",
        "7. Le contrôle Q/SPECT reprend les mêmes limites relatives sur la projection moyenne croppée.",
        "8. La comparaison côte à côte ne réalise aucun nouvel ajustement d'image.",
        "",
        "Contrôles",
        "---------",
        f"Timepoints analysés: {len(result['timepoints'])}",
        f"Timepoints incomplets: {sum(row['status'] != 'complete' for row in result['qc_table'])}",
        (
            "Augmentation moyenne des comptes primaires: "
            f"{np.mean(count_increases):.3f} %"
            if count_increases
            else "Augmentation des comptes: non calculable"
        ),
        (
            "Chevauchement moyen: "
            f"{np.mean(overlap_values):.2f} mm "
            f"({np.mean(overlap_percents):.2f} % de la longueur d'un FOV)"
            if overlap_values
            else "Chevauchement: non calculable"
        ),
        "Le tableau CSV conserve les coordonnées, lignes, DTCF, WSC, UID et sources.",
        "",
        "Statut",
        "------",
        "Cette cartographie est une correction FOV par FOV exploratoire.",
        "Elle ne remplace pas encore une correction ligne par ligne validée sur fantôme.",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def run(
    planar_dir: Path | None = None,
    qspect_dir: Path | None = None,
    patient_id: str | None = None,
    cycle_id: str | None = None,
    metadata_path: Path | None = DEFAULT_DTCF_METADATA_PATH,
) -> dict[str, Any]:
    patient = patient_id or os.environ.get("FIG_PATIENT", figure_layout.DEFAULT_PATIENT)
    cycle = cycle_id or os.environ.get("FIG_CYCLE", figure_layout.DEFAULT_CYCLE)
    result = analyze_cycle(
        planar_dir or planar_processing.default_planar_study_dir(),
        qspect_dir or qspect_processing.default_qspect_dir(),
        patient,
        cycle,
        metadata_path,
    )
    _write_csv(FOV_TABLE_PATH, result["fov_table"])
    _write_csv(OVERLAP_TABLE_PATH, result["overlap_table"])
    _write_csv(TIMEPOINT_QC_PATH, result["qc_table"])
    _write_csv(COUNT_CORRECTION_TABLE_PATH, result["count_correction_table"])
    _write_csv(FOV_CONTRIBUTION_TABLE_PATH, result["fov_contribution_table"])
    if result["timepoints"]:
        plot_fov_regions(result)
        plot_dtcf_profiles(result)
        plot_count_correction(result)
        plot_fov_regions_on_qspect(result)
        plot_planar_qspect_fov_comparison(result)
        plot_fov_count_contributions(result)
    write_report(result)
    shared_outputs = generate_shared_outputs()
    print(f"Saved: {FOV_TABLE_PATH}")
    print(f"Saved: {OVERLAP_TABLE_PATH}")
    print(f"Saved: {TIMEPOINT_QC_PATH}")
    print(f"Saved: {COUNT_CORRECTION_TABLE_PATH}")
    print(f"Saved: {FOV_CONTRIBUTION_TABLE_PATH}")
    print(f"Saved: {REGION_FIGURE_PATH}")
    print(f"Saved: {DTCF_FIGURE_PATH}")
    print(f"Saved: {COUNT_CORRECTION_FIGURE_PATH}")
    print(f"Saved: {QSPECT_REGION_FIGURE_PATH}")
    print(f"Saved: {SIDE_BY_SIDE_FIGURE_PATH}")
    print(f"Saved: {FOV_CONTRIBUTION_FIGURE_PATH}")
    print(f"Saved: {REPORT_PATH}")
    for path in shared_outputs:
        print(f"Saved: {path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-methods-only", action="store_true",
                        help="Render the four-method comparison using the existing shared CSVs.")
    args = parser.parse_args()
    if args.compare_methods_only:
        outputs = generate_four_method_outputs()
        if not outputs:
            parser.error("No matched global/FOV/pixel DTCF acquisition is available")
        for path in outputs:
            print(f"Saved: {path}")
    else:
        run()
