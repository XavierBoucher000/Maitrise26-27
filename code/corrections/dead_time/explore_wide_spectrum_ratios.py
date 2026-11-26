"""Explore planar spectral ratios, body size, and Q/SPECT DTCF availability.

This analysis addresses three related but deliberately separated questions:

1. Are the observed wide-spectrum/photopeak, wide-spectrum/primary-count,
   lower-scatter/photopeak and lower-scatter/general-scatter ratios stable
   within a patient-cycle and different between patients?
2. Are the cycle-mean ratios associated with weight or simple body-thickness
   proxies such as weight/height and BMI?
3. Do the anonymized Q/SPECT headers still contain the Siemens per-FOV DTCFs?

The ratio analysis compares two spatial supports (full image and Q/SPECT crop)
and three detector combinations (AP+PA, pixelwise geometric mean, and global
geometric mean).  Body-size figures show every available patient-cycle.  Their
cycle-level correlations are descriptive only because repeated cycles from the
same patient are not independent observations.

The ratio and body-size outputs are routed to ``fig/models`` because they are
candidate model inputs.  The DTCF inventory remains part of this module and
DTCF values are never invented when Image Comments are missing.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import re
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pydicom

from core import figure_layout, qspect_processing
from models import patient_sensitivity_generalized as generalized


OUTPUT_DIR = figure_layout.shared_dir(__file__)
MASTER_TABLE = (
    figure_layout.shared_dir(generalized.__file__) / "analysis_master_table.csv"
)

ENERGY_WINDOWS = (
    "lower_scatter",
    "photopeak",
    "upper_scatter",
    "low_energy_scatter",
)

COUNT_SUPPORTS = (
    ("full", "Image complète"),
    ("crop", "Crop Q/SPECT"),
)

COUNT_COMBINATIONS = (
    ("ap_pa", "ap_pa_counts", "AP + PA"),
    ("gm_pixel", "gm_counts", "GM pixel"),
    ("gm_global", "gm_global_counts", "GM globale"),
)

CYCLE_COLORS = {
    ("p11", "2026-05__Studies"): "#1F77B4",
    ("p11", "2026-07__Studies"): "#6F4C9B",
    ("p8", "2026-06__Studies"): "#D62728",
    ("p17", "2026-09__Studies"): "#2CA02C",
    ("p17", "2026-10__Studies"): "#00876C",
}

MONTH_LABELS = {
    "05": "mai",
    "06": "juin",
    "07": "juil.",
    "09": "sept.",
    "10": "oct.",
}

BODY_INDICES = (
    ("weight_kg", "Poids (kg)"),
    ("height_m", "Taille (m)"),
    ("weight_over_height_kg_per_m", "Poids / taille (kg/m)"),
)

SUPPORT_DIRECTORIES = {
    "full": "complet",
    "crop": "crop",
}

COMBINATION_DIRECTORIES = {
    "ap_pa": "AP_PA",
    "gm_pixel": "GM",
    "gm_global": "GM_globale",
}


def _float(row: Mapping[str, Any], field: str) -> float:
    value = float(row[field])
    if not np.isfinite(value):
        raise ValueError(f"Non-finite value for {field}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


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


def _cycle_label(patient: str, cycle: str) -> str:
    month = str(cycle)[5:7]
    return f"{patient.upper()} — {MONTH_LABELS.get(month, month)}"


def _body_label_offset(patient: str, cycle: str) -> tuple[int, int]:
    """Keep repeated patient-cycle labels legible on body-index figures."""
    return {
        ("p11", "2026-05__Studies"): (7, -15),
        ("p11", "2026-07__Studies"): (7, 8),
        ("p17", "2026-09__Studies"): (7, 8),
        ("p17", "2026-10__Studies"): (7, 8),
    }.get((patient, cycle), (7, 7))


def _cycle_sort(row: Mapping[str, Any]) -> tuple[int, str, str]:
    return figure_layout.patient_cycle_sort_key(
        str(row["patient_id"]), str(row["cycle_id"])
    )


def parse_dtcf_values(image_comments: Any) -> tuple[float, ...]:
    """Extract explicit decimal DTCF values without guessing FOV numbers.

    Siemens export wording can vary.  This conservative parser accepts values
    written directly after ``DTCF`` (for example ``DTCF=1.12``).  A comment is
    still flagged as present when it cannot be parsed, so its original export
    can be reviewed manually rather than silently interpreted.
    """
    text = str(image_comments or "")
    values = []
    for match in re.finditer(
        r"\bDTCF\b\s*(?:\[[^\]]*\]|\([^)]*\))?\s*[:=]?\s*"
        r"(1(?:\.\d+)?|[2-4](?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    ):
        value = float(match.group(1))
        if 1.0 <= value <= 5.0:
            values.append(value)
    return tuple(values)


def qspect_header_inventory(
    datasets: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Audit technical Q/SPECT header fields and derive cycle body metrics."""
    rows: list[dict[str, Any]] = []
    body_by_dataset: dict[str, dict[str, float]] = {}
    for dataset_key, spec in datasets.items():
        weights: list[float] = []
        heights: list[float] = []
        for series_dir in qspect_processing.find_qspect_series_dirs(spec.qspect_dir):
            first_file = next(iter(sorted(series_dir.glob("*.dcm"))), None)
            if first_file is None:
                continue
            ds = pydicom.dcmread(
                first_file,
                stop_before_pixels=True,
                force=True,
                specific_tags=[
                    "SeriesDescription",
                    "StudyDate",
                    "AcquisitionTime",
                    "ImageComments",
                    "PatientWeight",
                    "PatientSize",
                ],
            )
            weight = getattr(ds, "PatientWeight", None)
            height = getattr(ds, "PatientSize", None)
            try:
                weight_value = float(weight)
                if weight_value > 0.0:
                    weights.append(weight_value)
                else:
                    weight_value = math.nan
            except (TypeError, ValueError):
                weight_value = math.nan
            try:
                height_value = float(height)
                if height_value > 0.0:
                    heights.append(height_value)
                else:
                    height_value = math.nan
            except (TypeError, ValueError):
                height_value = math.nan
            comments = getattr(ds, "ImageComments", None)
            dtcf_values = parse_dtcf_values(comments)
            description = str(getattr(ds, "SeriesDescription", ""))
            rows.append(
                {
                    "dataset_key": dataset_key,
                    "patient_id": spec.patient_id,
                    "cycle_id": spec.cycle_id,
                    "timepoint": qspect_processing.day_label(description, 0),
                    "study_date": getattr(ds, "StudyDate", None),
                    "acquisition_time": getattr(ds, "AcquisitionTime", None),
                    "patient_weight_kg": weight_value,
                    "patient_height_m": height_value,
                    "image_comments_present": bool(str(comments or "").strip()),
                    "parsed_dtcf_count": len(dtcf_values),
                    "parsed_dtcf_values": ";".join(
                        f"{value:.6g}" for value in dtcf_values
                    ),
                    "series_dir": str(series_dir),
                }
            )
        if weights and heights:
            weight_kg = float(median(weights))
            height_m = float(median(heights))
            body_by_dataset[dataset_key] = {
                "weight_kg": weight_kg,
                "height_m": height_m,
                "weight_over_height_kg_per_m": weight_kg / height_m,
                "bmi_kg_per_m2": weight_kg / height_m**2,
                "weight_range_kg": max(weights) - min(weights),
                "height_range_m": max(heights) - min(heights),
            }
    rows.sort(key=_cycle_sort)
    return rows, body_by_dataset


def build_ratio_rows(
    master_rows: Sequence[Mapping[str, Any]],
    body_by_dataset: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    """Calculate spectral ratios for all support/combination modes."""
    output: list[dict[str, Any]] = []
    for row in master_rows:
        dtcf = _float(row, "dead_time_dtcf")
        body = body_by_dataset.get(str(row["dataset_key"]), {})
        for support, support_label in COUNT_SUPPORTS:
            for combination, count_suffix, combination_label in COUNT_COMBINATIONS:
                wide_counts = sum(
                    _float(row, f"counts_{support}_{window}_{count_suffix}")
                    for window in ENERGY_WINDOWS
                )
                photopeak_counts = _float(
                    row, f"counts_{support}_photopeak_{count_suffix}"
                )
                lower_scatter_counts = _float(
                    row, f"counts_{support}_lower_scatter_{count_suffix}"
                )
                general_scatter_counts = _float(
                    row, f"counts_{support}_low_energy_scatter_{count_suffix}"
                )
                primary_counts = _float(
                    row, f"counts_{support}_primary_tew_{count_suffix}"
                )
                if min(
                    wide_counts,
                    photopeak_counts,
                    lower_scatter_counts,
                    general_scatter_counts,
                    primary_counts,
                ) <= 0.0:
                    raise ValueError(
                        f"Non-positive spectral count for {row.get('dataset_key')} "
                        f"{row.get('timepoint')} ({support}, {combination})"
                    )
                output.append(
                    {
                        "dataset_key": row["dataset_key"],
                        "patient_id": row["patient_id"],
                        "cycle_id": row["cycle_id"],
                        "timepoint": row["timepoint"],
                        "planar_day": _float(row, "planar_day"),
                        "count_support": support,
                        "count_support_label": support_label,
                        "count_combination": combination,
                        "count_combination_label": combination_label,
                        "wide_spectrum_counts": wide_counts,
                        "photopeak_counts": photopeak_counts,
                        "lower_scatter_counts": lower_scatter_counts,
                        "general_scatter_counts": general_scatter_counts,
                        "primary_tew_counts": primary_counts,
                        "wide_over_photopeak": wide_counts / photopeak_counts,
                        "wide_over_primary": wide_counts / primary_counts,
                        "lower_over_photopeak": (
                            lower_scatter_counts / photopeak_counts
                        ),
                        "lower_over_general_scatter": (
                            lower_scatter_counts / general_scatter_counts
                        ),
                        "general_scatter_over_photopeak": (
                            general_scatter_counts / photopeak_counts
                        ),
                        "photopeak_fraction_of_wide": photopeak_counts / wide_counts,
                        "primary_fraction_of_wide": primary_counts / wide_counts,
                        "wide_spectrum_mean_cps": _float(
                            row, "wide_spectrum_mean_cps"
                        ),
                        "planar_global_dtcf": dtcf,
                        "planar_global_count_loss_percent": _float(
                            row, "dead_time_loss_percent"
                        ),
                        **body,
                    }
                )
    support_order = {name: index for index, (name, _) in enumerate(COUNT_SUPPORTS)}
    combination_order = {
        name: index for index, (name, _, _) in enumerate(COUNT_COMBINATIONS)
    }
    return sorted(
        output,
        key=lambda item: (
            *_cycle_sort(item),
            float(item["planar_day"]),
            support_order[str(item["count_support"])],
            combination_order[str(item["count_combination"])],
        ),
    )


def _sample_cv_percent(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    if array.size < 2 or float(np.mean(array)) == 0.0:
        return math.nan
    return 100.0 * float(np.std(array, ddof=1) / np.mean(array))


def summarize_cycles(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["dataset_key"]),
            str(row["count_support"]),
            str(row["count_combination"]),
        )
        grouped.setdefault(key, []).append(row)
    summaries = []
    for dataset_rows in grouped.values():
        first = dataset_rows[0]
        wide_photo = [float(row["wide_over_photopeak"]) for row in dataset_rows]
        wide_primary = [float(row["wide_over_primary"]) for row in dataset_rows]
        lower_photo = [
            float(row["lower_over_photopeak"]) for row in dataset_rows
        ]
        lower_general = [
            float(row["lower_over_general_scatter"]) for row in dataset_rows
        ]
        general_photopeak = [
            float(row["general_scatter_over_photopeak"])
            for row in dataset_rows
        ]
        summaries.append(
            {
                "dataset_key": first["dataset_key"],
                "patient_id": first["patient_id"],
                "cycle_id": first["cycle_id"],
                "count_support": first["count_support"],
                "count_support_label": first["count_support_label"],
                "count_combination": first["count_combination"],
                "count_combination_label": first["count_combination_label"],
                "number_of_timepoints": len(dataset_rows),
                "mean_wide_over_photopeak": float(np.mean(wide_photo)),
                "sd_wide_over_photopeak": (
                    float(np.std(wide_photo, ddof=1))
                    if len(wide_photo) > 1
                    else math.nan
                ),
                "cv_wide_over_photopeak_percent": _sample_cv_percent(wide_photo),
                "mean_wide_over_primary": float(np.mean(wide_primary)),
                "sd_wide_over_primary": (
                    float(np.std(wide_primary, ddof=1))
                    if len(wide_primary) > 1
                    else math.nan
                ),
                "cv_wide_over_primary_percent": _sample_cv_percent(wide_primary),
                "mean_lower_over_photopeak": float(np.mean(lower_photo)),
                "sd_lower_over_photopeak": (
                    float(np.std(lower_photo, ddof=1))
                    if len(lower_photo) > 1
                    else math.nan
                ),
                "cv_lower_over_photopeak_percent": _sample_cv_percent(
                    lower_photo
                ),
                "mean_lower_over_general_scatter": float(
                    np.mean(lower_general)
                ),
                "sd_lower_over_general_scatter": (
                    float(np.std(lower_general, ddof=1))
                    if len(lower_general) > 1
                    else math.nan
                ),
                "cv_lower_over_general_scatter_percent": _sample_cv_percent(
                    lower_general
                ),
                "mean_general_scatter_over_photopeak": float(
                    np.mean(general_photopeak)
                ),
                "sd_general_scatter_over_photopeak": (
                    float(np.std(general_photopeak, ddof=1))
                    if len(general_photopeak) > 1
                    else math.nan
                ),
                "cv_general_scatter_over_photopeak_percent": _sample_cv_percent(
                    general_photopeak
                ),
                "weight_kg": first.get("weight_kg"),
                "height_m": first.get("height_m"),
                "weight_over_height_kg_per_m": first.get(
                    "weight_over_height_kg_per_m"
                ),
                "bmi_kg_per_m2": first.get("bmi_kg_per_m2"),
                "mean_planar_global_dtcf": float(
                    np.mean(
                        [float(row["planar_global_dtcf"]) for row in dataset_rows]
                    )
                ),
                "maximum_planar_count_loss_percent": float(
                    np.max(
                        [
                            float(row["planar_global_count_loss_percent"])
                            for row in dataset_rows
                        ]
                    )
                ),
            }
        )
    support_order = {name: index for index, (name, _) in enumerate(COUNT_SUPPORTS)}
    combination_order = {
        name: index for index, (name, _, _) in enumerate(COUNT_COMBINATIONS)
    }
    return sorted(
        summaries,
        key=lambda row: (
            *_cycle_sort(row),
            support_order[str(row["count_support"])],
            combination_order[str(row["count_combination"])],
        ),
    )


def summarize_patients(
    cycle_summaries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Average repeated cycles before any body-size association is computed."""
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in cycle_summaries:
        key = (
            str(row["patient_id"]),
            str(row["count_support"]),
            str(row["count_combination"]),
        )
        grouped.setdefault(key, []).append(row)

    output: list[dict[str, Any]] = []
    for group in grouped.values():
        first = group[0]
        body_values: dict[str, float] = {}
        for field, _label in BODY_INDICES:
            values = [
                float(row[field])
                for row in group
                if row.get(field) not in (None, "")
                and np.isfinite(float(row[field]))
            ]
            body_values[field] = float(np.median(values)) if values else math.nan
        output.append(
            {
                "patient_id": first["patient_id"],
                "number_of_cycles": len(group),
                "count_support": first["count_support"],
                "count_support_label": first["count_support_label"],
                "count_combination": first["count_combination"],
                "count_combination_label": first["count_combination_label"],
                "mean_wide_over_photopeak": float(
                    np.mean(
                        [float(row["mean_wide_over_photopeak"]) for row in group]
                    )
                ),
                "mean_wide_over_primary": float(
                    np.mean(
                        [float(row["mean_wide_over_primary"]) for row in group]
                    )
                ),
                "mean_lower_over_photopeak": float(
                    np.mean(
                        [
                            float(row["mean_lower_over_photopeak"])
                            for row in group
                        ]
                    )
                ),
                "mean_lower_over_general_scatter": float(
                    np.mean(
                        [
                            float(row["mean_lower_over_general_scatter"])
                            for row in group
                        ]
                    )
                ),
                "mean_general_scatter_over_photopeak": float(
                    np.mean(
                        [
                            float(row["mean_general_scatter_over_photopeak"])
                            for row in group
                        ]
                    )
                ),
                **body_values,
            }
        )

    support_order = {name: index for index, (name, _) in enumerate(COUNT_SUPPORTS)}
    combination_order = {
        name: index for index, (name, _, _) in enumerate(COUNT_COMBINATIONS)
    }
    return sorted(
        output,
        key=lambda row: (
            figure_layout.patient_cycle_sort_key(str(row["patient_id"]), "")[0],
            support_order[str(row["count_support"])],
            combination_order[str(row["count_combination"])],
        ),
    )


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def _mode_rows(
    rows: Sequence[Mapping[str, Any]], support: str, combination: str
) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if str(row["count_support"]) == support
        and str(row["count_combination"]) == combination
    ]


def _mode_directory(root: Path, support: str, combination: str) -> Path:
    return (
        Path(root)
        / SUPPORT_DIRECTORIES[support]
        / COMBINATION_DIRECTORIES[combination]
    )


def plot_mode_ratio_vs_time(
    rows: Sequence[Mapping[str, Any]],
    support: str,
    combination: str,
    field: str,
    denominator_label: str,
    path: Path,
    numerator_label: str = "Wide spectrum",
) -> Path:
    """Plot one ratio for one spatial support and detector combination."""
    selected_rows = _mode_rows(rows, support, combination)
    figure, axis = plt.subplots(
        figsize=(10.5, 7.0), facecolor="white", layout="constrained"
    )
    dataset_keys = list(
        dict.fromkeys(str(row["dataset_key"]) for row in selected_rows)
    )
    for key in dataset_keys:
        cycle_rows = [
            row for row in selected_rows if str(row["dataset_key"]) == key
        ]
        cycle_rows.sort(key=lambda row: float(row["planar_day"]))
        patient = str(cycle_rows[0]["patient_id"])
        cycle = str(cycle_rows[0]["cycle_id"])
        axis.plot(
            [float(row["planar_day"]) for row in cycle_rows],
            [float(row[field]) for row in cycle_rows],
            marker="o",
            markersize=8,
            linewidth=2.3,
            color=CYCLE_COLORS.get((patient, cycle), "#777777"),
            label=_cycle_label(patient, cycle),
        )
    axis.set_xlabel("Temps après la première acquisition (jours)", fontsize=15)
    axis.set_ylabel(f"{numerator_label} / {denominator_label}", fontsize=15)
    axis.tick_params(labelsize=13)
    axis.grid(alpha=0.25, linestyle="--")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=11, ncol=2)
    support_label = dict(COUNT_SUPPORTS)[support]
    combination_label = next(
        label
        for name, _suffix, label in COUNT_COMBINATIONS
        if name == combination
    )
    axis.set_title(
        f"{support_label} — {combination_label}",
        fontsize=20,
        fontweight="bold",
    )
    return _save(figure, path)


def plot_mode_body_relationship(
    cycle_summaries: Sequence[Mapping[str, Any]],
    support: str,
    combination: str,
    body_field: str,
    body_label: str,
    path: Path,
) -> Path:
    """Compare both ratios with one body index using every available cycle."""
    selected = _mode_rows(cycle_summaries, support, combination)
    figure, axes = plt.subplots(
        2, 2, figsize=(15.0, 11.0), facecolor="white", layout="constrained"
    )
    panels = (
        ("mean_wide_over_photopeak", "Wide spectrum / Photopeak"),
        ("mean_wide_over_primary", "Wide spectrum / Primary counts (TEW)"),
        ("mean_lower_over_photopeak", "Lower scatter / Photopeak"),
        (
            "mean_lower_over_general_scatter",
            "Lower scatter / General scatter",
        ),
    )
    for axis, (ratio_field, ratio_label) in zip(axes.flat, panels):
        complete = [
            row
            for row in selected
            if row.get(body_field) not in (None, "")
            and np.isfinite(float(row[body_field]))
        ]
        for row in complete:
            patient = str(row["patient_id"])
            cycle = str(row["cycle_id"])
            color = CYCLE_COLORS.get((patient, cycle), "#777777")
            axis.scatter(
                float(row[body_field]),
                float(row[ratio_field]),
                s=115,
                color=color,
                edgecolor="black",
                linewidth=0.8,
                zorder=3,
            )
            axis.annotate(
                _cycle_label(patient, cycle),
                (float(row[body_field]), float(row[ratio_field])),
                xytext=_body_label_offset(patient, cycle),
                textcoords="offset points",
                fontsize=12,
                fontweight="bold",
            )
        r_value = _pearson(complete, body_field, ratio_field)
        if len(complete) >= 2:
            x_values = np.asarray([float(row[body_field]) for row in complete])
            y_values = np.asarray([float(row[ratio_field]) for row in complete])
            if float(np.ptp(x_values)) > 0.0:
                slope, intercept = np.polyfit(x_values, y_values, 1)
                x_line = np.linspace(float(x_values.min()), float(x_values.max()), 100)
                axis.plot(
                    x_line,
                    slope * x_line + intercept,
                    color="#555555",
                    linewidth=1.8,
                    linestyle="--",
                    zorder=2,
                )
        axis.text(
            0.50,
            0.95,
            f"r = {r_value:.2f} ({len(complete)} cycles)",
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=13,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.80},
        )
        axis.set_xlabel(body_label, fontsize=15)
        axis.set_ylabel("Ratio moyen par cycle", fontsize=15)
        axis.set_title(ratio_label, fontsize=17, fontweight="bold")
        axis.tick_params(labelsize=13)
        axis.grid(alpha=0.25, linestyle="--")
        axis.spines[["top", "right"]].set_visible(False)
    support_label = dict(COUNT_SUPPORTS)[support]
    combination_label = next(
        label
        for name, _suffix, label in COUNT_COMBINATIONS
        if name == combination
    )
    figure.suptitle(
        f"{support_label} — {combination_label} — {body_label}",
        fontsize=20,
        fontweight="bold",
    )
    return _save(figure, path)


def plot_mode_weight_timepoints(
    rows: Sequence[Mapping[str, Any]],
    support: str,
    combination: str,
    path: Path,
    day0_only: bool = False,
    ratio_panels: Sequence[tuple[str, str]] | None = None,
    body_field: str = "weight_kg",
    body_label: str = "Poids (kg)",
) -> Path:
    """Plot ratio trends against one body index at Day0 or every timepoint."""
    selected = _mode_rows(rows, support, combination)
    if day0_only:
        # J0 is the first available acquisition of each dosimetry cycle.  Some
        # second cycles start with a DICOM label of Day1 even though their
        # analysis-relative time is zero, so filtering the text label would
        # incorrectly discard P11-July and P17-October.
        first_by_dataset: dict[str, Mapping[str, Any]] = {}
        for row in selected:
            dataset = str(row["dataset_key"])
            current = first_by_dataset.get(dataset)
            if current is None or float(row["planar_day"]) < float(
                current["planar_day"]
            ):
                first_by_dataset[dataset] = row
        selected = list(first_by_dataset.values())
    panels = tuple(
        ratio_panels
        or (
            ("wide_over_photopeak", "Wide spectrum / Photopeak"),
            ("wide_over_primary", "Wide spectrum / Primary counts (TEW)"),
            ("lower_over_photopeak", "Lower scatter / Photopeak"),
            (
                "general_scatter_over_photopeak",
                "General scatter / Photopeak",
            ),
        )
    )
    marker_by_timepoint = {
        "Day0": "o",
        "Day1": "s",
        "Day2": "^",
        "Day3": "D",
        "Day6": "*",
    }
    if len(panels) == 1:
        figure, axis = plt.subplots(
            figsize=(10.5, 7.2), facecolor="white", layout="constrained"
        )
        axes_flat = [axis]
    else:
        figure, axes = plt.subplots(
            2, 2, figsize=(15.0, 11.0), facecolor="white", layout="constrained"
        )
        axes_flat = list(axes.flat)
    for axis, (ratio_field, ratio_label) in zip(axes_flat, panels):
        fit_rows: list[dict[str, float]] = []
        if day0_only:
            for row in selected:
                patient = str(row["patient_id"])
                cycle = str(row["cycle_id"])
                axis.scatter(
                    float(row[body_field]),
                    float(row[ratio_field]),
                    s=110,
                    marker="o",
                    color=CYCLE_COLORS.get((patient, cycle), "#777777"),
                    edgecolor="black",
                    linewidth=0.8,
                    zorder=3,
                )
                axis.annotate(
                    _cycle_label(patient, cycle),
                    (float(row[body_field]), float(row[ratio_field])),
                    xytext=_body_label_offset(patient, cycle),
                    textcoords="offset points",
                    fontsize=11,
                    fontweight="bold",
                )
                fit_rows.append(
                    {
                        "body_value": float(row[body_field]),
                        "ratio": float(row[ratio_field]),
                    }
                )
        else:
            dataset_keys = list(
                dict.fromkeys(str(row["dataset_key"]) for row in selected)
            )
            for dataset in dataset_keys:
                group = [
                    row for row in selected if str(row["dataset_key"]) == dataset
                ]
                group.sort(key=lambda row: float(row["planar_day"]))
                patient = str(group[0]["patient_id"])
                cycle = str(group[0]["cycle_id"])
                color = CYCLE_COLORS.get((patient, cycle), "#777777")
                x = float(group[0][body_field])
                values = np.asarray(
                    [float(row[ratio_field]) for row in group], dtype=float
                )
                axis.plot(
                    [x, x],
                    [float(values.min()), float(values.max())],
                    color=color,
                    linewidth=1.5,
                    alpha=0.45,
                    zorder=1,
                )
                for row in group:
                    axis.scatter(
                        x,
                        float(row[ratio_field]),
                        s=65,
                        marker=marker_by_timepoint.get(
                            str(row["timepoint"]), "o"
                        ),
                        color=color,
                        edgecolor="black",
                        linewidth=0.6,
                        alpha=0.85,
                        zorder=3,
                    )
                mean_value = float(np.mean(values))
                axis.scatter(
                    x,
                    mean_value,
                    s=130,
                    marker="X",
                    color=color,
                    edgecolor="black",
                    linewidth=0.9,
                    zorder=4,
                )
                label_offset = _body_label_offset(patient, cycle)
                if (patient, cycle) == ("p17", "2026-09__Studies"):
                    label_offset = (10, -24)
                elif (patient, cycle) == ("p17", "2026-10__Studies"):
                    label_offset = (-92, 12)
                axis.annotate(
                    _cycle_label(patient, cycle),
                    (x, mean_value),
                    xytext=label_offset,
                    textcoords="offset points",
                    fontsize=11,
                    fontweight="bold",
                )
                fit_rows.append({"body_value": x, "ratio": mean_value})

        if len(fit_rows) >= 2:
            x_values = np.asarray(
                [row["body_value"] for row in fit_rows], dtype=float
            )
            y_values = np.asarray([row["ratio"] for row in fit_rows], dtype=float)
            if float(np.ptp(x_values)) > 0.0:
                slope, intercept = np.polyfit(x_values, y_values, 1)
                x_line = np.linspace(
                    float(x_values.min()), float(x_values.max()), 100
                )
                axis.plot(
                    x_line,
                    slope * x_line + intercept,
                    color="#555555",
                    linewidth=1.8,
                    linestyle="--",
                    zorder=2,
                )
            r_value = float(np.corrcoef(x_values, y_values)[0, 1])
            unit_label = "cycles à J0" if day0_only else "cycles"
            axis.text(
                0.50,
                0.95,
                f"r = {r_value:.2f} ({len(fit_rows)} {unit_label})",
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=13,
                fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.80},
            )
        axis.set_title(ratio_label, fontsize=17, fontweight="bold")
        axis.set_xlabel(body_label, fontsize=15)
        axis.set_ylabel("Ratio", fontsize=15)
        axis.tick_params(labelsize=13)
        axis.grid(alpha=0.25, linestyle="--")
        axis.spines[["top", "right"]].set_visible(False)

    support_label = dict(COUNT_SUPPORTS)[support]
    combination_label = next(
        label
        for name, _suffix, label in COUNT_COMBINATIONS
        if name == combination
    )
    selection_label = (
        "premier timepoint de chaque cycle (J0)"
        if day0_only
        else "tous les timepoints"
    )
    figure.suptitle(
        f"{support_label} — {combination_label} — {selection_label}",
        fontsize=20,
        fontweight="bold",
    )
    if not day0_only:
        handles = [
            Line2D(
                [0],
                [0],
                marker=marker,
                color="none",
                markerfacecolor="#777777",
                markeredgecolor="black",
                markersize=8,
                label=timepoint.replace("Day", "J"),
            )
            for timepoint, marker in marker_by_timepoint.items()
        ]
        handles.append(
            Line2D(
                [0],
                [0],
                marker="X",
                color="none",
                markerfacecolor="#777777",
                markeredgecolor="black",
                markersize=9,
                label="Moyenne du cycle",
            )
        )
        figure.legend(
            handles=handles,
            loc="outside lower center",
            ncol=6,
            frameon=False,
            fontsize=11,
        )
    return _save(figure, path)


def plot_ratio_modes_vs_time(
    rows: Sequence[Mapping[str, Any]],
    field: str,
    denominator_label: str,
    path: Path,
    numerator_label: str = "Wide spectrum",
) -> Path:
    """Show the same ratio for the six support/combination modes."""
    figure, axes = plt.subplots(
        2, 3, figsize=(17.5, 10.2), facecolor="white", layout="constrained"
    )
    dataset_keys = list(dict.fromkeys(str(row["dataset_key"]) for row in rows))
    for support_index, (support, support_label) in enumerate(COUNT_SUPPORTS):
        for combination_index, (combination, _suffix, combination_label) in enumerate(
            COUNT_COMBINATIONS
        ):
            axis = axes[support_index, combination_index]
            panel_rows = _mode_rows(rows, support, combination)
            for key in dataset_keys:
                selected = [
                    row for row in panel_rows if str(row["dataset_key"]) == key
                ]
                if not selected:
                    continue
                selected.sort(key=lambda row: float(row["planar_day"]))
                patient = str(selected[0]["patient_id"])
                cycle = str(selected[0]["cycle_id"])
                axis.plot(
                    [float(row["planar_day"]) for row in selected],
                    [float(row[field]) for row in selected],
                    marker="o",
                    markersize=6,
                    linewidth=2.0,
                    color=CYCLE_COLORS.get((patient, cycle), "#777777"),
                    label=_cycle_label(patient, cycle),
                )
            axis.set_title(combination_label, fontsize=17, fontweight="bold")
            axis.set_xlabel("Temps (jours)", fontsize=14)
            if combination_index == 0:
                axis.set_ylabel(
                    f"{support_label}\nRatio de comptes", fontsize=14
                )
            axis.tick_params(labelsize=12)
            axis.grid(alpha=0.25, linestyle="--")
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=5,
        frameon=False,
        fontsize=12,
    )
    figure.suptitle(
        f"{numerator_label} / {denominator_label}",
        fontsize=23,
        fontweight="bold",
    )
    return _save(figure, path)


def plot_cycle_cv(
    summaries: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    datasets = list(dict.fromkeys(str(row["dataset_key"]) for row in summaries))
    modes = [
        (support, combination)
        for support, _label in COUNT_SUPPORTS
        for combination, _suffix, _label2 in COUNT_COMBINATIONS
    ]
    lookup = {
        (
            str(row["dataset_key"]),
            str(row["count_support"]),
            str(row["count_combination"]),
        ): row
        for row in summaries
    }
    figure, axes = plt.subplots(
        1, 2, figsize=(17.0, 7.0), facecolor="white", layout="constrained"
    )
    panels = (
        ("cv_wide_over_photopeak_percent", "Wide spectrum / Photopeak"),
        ("cv_wide_over_primary_percent", "Wide spectrum / Primary counts (TEW)"),
    )
    all_values = [
        float(row[field])
        for field, _title in panels
        for row in summaries
        if np.isfinite(float(row[field]))
    ]
    vmax = max(all_values) if all_values else 1.0
    image = None
    for axis, (field, title) in zip(axes, panels):
        matrix = np.asarray(
            [
                [float(lookup[(dataset, support, combination)][field]) for support, combination in modes]
                for dataset in datasets
            ],
            dtype=float,
        )
        image = axis.imshow(matrix, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix[row_index, column_index]
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white" if value > 0.58 * vmax else "black",
                    fontweight="bold",
                )
        axis.set_xticks(
            np.arange(len(modes)),
            [
                f"{dict(COUNT_SUPPORTS)[support]}\n{next(label for name, _suffix, label in COUNT_COMBINATIONS if name == combination)}"
                for support, combination in modes
            ],
            rotation=35,
            ha="right",
        )
        axis.set_yticks(
            np.arange(len(datasets)),
            [
                _cycle_label(
                    str(lookup[(dataset, modes[0][0], modes[0][1])]["patient_id"]),
                    str(lookup[(dataset, modes[0][0], modes[0][1])]["cycle_id"]),
                )
                for dataset in datasets
            ],
        )
        axis.set_title(title, fontsize=18, fontweight="bold")
        axis.tick_params(labelsize=11)
    if image is not None:
        colorbar = figure.colorbar(image, ax=axes, shrink=0.86)
        colorbar.set_label("CV intra-cycle (%)", fontsize=13)
        colorbar.ax.tick_params(labelsize=11)
    figure.suptitle(
        "Variabilité temporelle des six modes de comptage",
        fontsize=22,
        fontweight="bold",
    )
    return _save(figure, path)


def plot_mode_cycle_cv(
    summaries: Sequence[Mapping[str, Any]],
    support: str,
    combination: str,
    path: Path,
) -> Path:
    """Show temporal variability for one support/combination mode."""
    selected = _mode_rows(summaries, support, combination)
    labels = [
        _cycle_label(str(row["patient_id"]), str(row["cycle_id"]))
        for row in selected
    ]
    positions = np.arange(len(selected), dtype=float)
    width = 0.36
    figure, axis = plt.subplots(
        figsize=(11.0, 7.0), facecolor="white", layout="constrained"
    )
    axis.bar(
        positions - width / 2,
        [float(row["cv_wide_over_photopeak_percent"]) for row in selected],
        width,
        label="Wide spectrum / Photopeak",
        color="#2C7FB8",
    )
    axis.bar(
        positions + width / 2,
        [float(row["cv_wide_over_primary_percent"]) for row in selected],
        width,
        label="Wide spectrum / Primary counts (TEW)",
        color="#F28E2B",
    )
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylabel("CV intra-cycle (%)", fontsize=15)
    axis.tick_params(labelsize=13)
    axis.grid(axis="y", alpha=0.25, linestyle="--")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=12)
    support_label = dict(COUNT_SUPPORTS)[support]
    combination_label = next(
        label
        for name, _suffix, label in COUNT_COMBINATIONS
        if name == combination
    )
    axis.set_title(
        f"{support_label} — {combination_label}",
        fontsize=20,
        fontweight="bold",
    )
    return _save(figure, path)


def plot_body_index_modes(
    summaries: Sequence[Mapping[str, Any]],
    field: str,
    denominator_label: str,
    body_field: str,
    body_label: str,
    path: Path,
) -> Path:
    figure, axes = plt.subplots(
        2, 3, figsize=(17.5, 10.0), facecolor="white", layout="constrained"
    )
    for support_index, (support, support_label) in enumerate(COUNT_SUPPORTS):
        for combination_index, (combination, _suffix, combination_label) in enumerate(
            COUNT_COMBINATIONS
        ):
            axis = axes[support_index, combination_index]
            panel_rows = _mode_rows(summaries, support, combination)
            for row in panel_rows:
                x = row.get(body_field)
                if x in (None, "") or not np.isfinite(float(x)):
                    continue
                patient = str(row["patient_id"])
                cycle = str(row["cycle_id"])
                axis.scatter(
                    float(x),
                    float(row[field]),
                    s=90,
                    color=CYCLE_COLORS.get((patient, cycle), "#777777"),
                    edgecolor="black",
                    linewidth=0.7,
                    zorder=3,
                )
                axis.annotate(
                    _cycle_label(patient, cycle),
                    (float(x), float(row[field])),
                    xytext=_body_label_offset(patient, cycle),
                    textcoords="offset points",
                    fontsize=10,
                )
            axis.set_title(combination_label, fontsize=17, fontweight="bold")
            axis.set_xlabel(body_label, fontsize=14)
            if combination_index == 0:
                axis.set_ylabel(
                    f"{support_label}\nRatio moyen", fontsize=14
                )
            axis.tick_params(labelsize=12)
            axis.grid(alpha=0.25, linestyle="--")
            axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        f"Wide spectrum / {denominator_label} selon {body_label.lower()}",
        fontsize=22,
        fontweight="bold",
    )
    return _save(figure, path)


def _pearson(rows: Sequence[Mapping[str, Any]], x: str, y: str) -> float:
    values = [
        (float(row[x]), float(row[y]))
        for row in rows
        if row.get(x) not in (None, "") and row.get(y) not in (None, "")
    ]
    if len(values) < 3:
        return math.nan
    x_values, y_values = map(np.asarray, zip(*values))
    if np.std(x_values) == 0.0 or np.std(y_values) == 0.0:
        return math.nan
    return float(np.corrcoef(x_values, y_values)[0, 1])


def plot_effective_sensitivity_vs_weight(
    master_rows: Sequence[Mapping[str, Any]],
    body_by_dataset: Mapping[str, Mapping[str, float]],
    path: Path,
) -> Path:
    """Show crop/GM-global effective sensitivity versus weight by cycle."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in master_rows:
        grouped.setdefault(str(row["dataset_key"]), []).append(row)
    panels = (
        ("photopeak", "Photopeak"),
        ("primary_tew", "Primary counts (TEW)"),
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(15.0, 6.6), facecolor="white", layout="constrained"
    )
    for axis, (count_key, panel_title) in zip(axes, panels):
        cycle_values: list[dict[str, Any]] = []
        for dataset, group in grouped.items():
            body = body_by_dataset.get(dataset, {})
            if body.get("weight_kg") in (None, ""):
                continue
            sensitivities = []
            for row in group:
                duration = _float(row, "actual_frame_duration_s")
                dtcf = _float(row, "dead_time_dtcf")
                activity = _float(row, "qspect_activity_at_planar_time_mbq")
                counts = _float(
                    row, f"counts_crop_{count_key}_gm_global_counts"
                )
                sensitivities.append(counts / duration * dtcf / activity)
            values = np.asarray(sensitivities, dtype=float)
            first = group[0]
            cycle_values.append(
                {
                    "patient_id": str(first["patient_id"]),
                    "cycle_id": str(first["cycle_id"]),
                    "weight_kg": float(body["weight_kg"]),
                    "mean": float(np.mean(values)),
                    "sd": (
                        float(np.std(values, ddof=1))
                        if values.size > 1
                        else math.nan
                    ),
                }
            )
        cycle_values.sort(key=_cycle_sort)
        x_values = np.asarray(
            [float(row["weight_kg"]) for row in cycle_values], dtype=float
        )
        y_values = np.asarray(
            [float(row["mean"]) for row in cycle_values], dtype=float
        )
        for row in cycle_values:
            patient = str(row["patient_id"])
            cycle = str(row["cycle_id"])
            axis.errorbar(
                float(row["weight_kg"]),
                float(row["mean"]),
                yerr=float(row["sd"]),
                fmt="o",
                markersize=9,
                capsize=5,
                color=CYCLE_COLORS.get((patient, cycle), "#777777"),
                markeredgecolor="black",
                markeredgewidth=0.7,
                linewidth=1.7,
                zorder=3,
            )
            label_offset = _body_label_offset(patient, cycle)
            if (patient, cycle) == ("p17", "2026-09__Studies"):
                label_offset = (8, -17)
            axis.annotate(
                _cycle_label(patient, cycle),
                (float(row["weight_kg"]), float(row["mean"])),
                xytext=label_offset,
                textcoords="offset points",
                fontsize=11,
                fontweight="bold",
            )
        if len(cycle_values) >= 2 and float(np.ptp(x_values)) > 0.0:
            slope, intercept = np.polyfit(x_values, y_values, 1)
            x_line = np.linspace(float(x_values.min()), float(x_values.max()), 100)
            axis.plot(
                x_line,
                slope * x_line + intercept,
                color="#555555",
                linestyle="--",
                linewidth=1.8,
                zorder=2,
            )
        r_value = float(np.corrcoef(x_values, y_values)[0, 1])
        axis.text(
            0.50,
            0.95,
            f"r = {r_value:.2f} ({len(cycle_values)} cycles)",
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=13,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.80},
        )
        axis.set_title(panel_title, fontsize=17, fontweight="bold")
        axis.set_xlabel("Poids (kg)", fontsize=15)
        axis.set_ylabel("Sensibilité effective moyenne (cps/MBq)", fontsize=15)
        axis.tick_params(labelsize=13)
        axis.grid(alpha=0.25, linestyle="--")
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        "Sensibilité effective selon le poids — crop Q/SPECT, GM globale",
        fontsize=20,
        fontweight="bold",
    )
    return _save(figure, path)


def build_body_association_rows(
    cycle_summaries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Describe body-size associations using every available patient-cycle."""
    rows: list[dict[str, Any]] = []
    ratio_fields = (
        ("mean_wide_over_photopeak", "Wide spectrum / Photopeak"),
        ("mean_wide_over_primary", "Wide spectrum / Primary counts (TEW)"),
        ("mean_lower_over_photopeak", "Lower scatter / Photopeak"),
        (
            "mean_lower_over_general_scatter",
            "Lower scatter / General scatter",
        ),
    )
    for support, support_label in COUNT_SUPPORTS:
        for combination, _suffix, combination_label in COUNT_COMBINATIONS:
            selected = _mode_rows(cycle_summaries, support, combination)
            for ratio_field, ratio_label in ratio_fields:
                for body_field, body_label in BODY_INDICES:
                    complete = [
                        row
                        for row in selected
                        if row.get(body_field) not in (None, "")
                        and np.isfinite(float(row[body_field]))
                    ]
                    rows.append(
                        {
                            "count_support": support,
                            "count_support_label": support_label,
                            "count_combination": combination,
                            "count_combination_label": combination_label,
                            "ratio_field": ratio_field,
                            "ratio_label": ratio_label,
                            "body_index": body_field,
                            "body_index_label": body_label,
                            "number_of_cycles": len(complete),
                            "number_of_patients": len(
                                {str(row["patient_id"]) for row in complete}
                            ),
                            "pearson_r": _pearson(
                                complete, body_field, ratio_field
                            ),
                        }
                    )
    return rows


def plot_body_association_heatmap(
    association_rows: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    modes = [
        (support, combination)
        for support, _support_label in COUNT_SUPPORTS
        for combination, _suffix, _combination_label in COUNT_COMBINATIONS
    ]
    ratio_indices = (
        ("mean_wide_over_photopeak", "Wide spectrum/Photopeak"),
        ("mean_wide_over_primary", "Wide spectrum/Primary (TEW)"),
        ("mean_lower_over_photopeak", "Lower scatter/Photopeak"),
        (
            "mean_lower_over_general_scatter",
            "Lower scatter/General scatter",
        ),
    )
    row_specs = [
        (ratio_field, ratio_label, body_field, body_label)
        for ratio_field, ratio_label in ratio_indices
        for body_field, body_label in BODY_INDICES
    ]
    lookup = {
        (
            str(row["ratio_field"]),
            str(row["body_index"]),
            str(row["count_support"]),
            str(row["count_combination"]),
        ): float(row["pearson_r"])
        for row in association_rows
    }
    matrix = np.asarray(
        [
            [
                lookup[(ratio_field, body_field, support, combination)]
                for support, combination in modes
            ]
            for ratio_field, _ratio_label, body_field, _body_label in row_specs
        ],
        dtype=float,
    )
    figure, axis = plt.subplots(
        figsize=(15.5, 13.0), facecolor="white", layout="constrained"
    )
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if abs(value) > 0.58 else "black",
            )
    axis.set_xticks(
        np.arange(len(modes)),
        [
            f"{dict(COUNT_SUPPORTS)[support]}\n"
            f"{next(label for name, _suffix, label in COUNT_COMBINATIONS if name == combination)}"
            for support, combination in modes
        ],
        rotation=30,
        ha="right",
    )
    axis.set_yticks(
        np.arange(len(row_specs)),
        [
            f"{ratio_label} — {body_label}"
            for _ratio_field, ratio_label, _body_field, body_label in row_specs
        ],
    )
    axis.tick_params(labelsize=11)
    axis.set_title(
        "Association descriptive des ratios avec le gabarit",
        fontsize=21,
        fontweight="bold",
        pad=14,
    )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.88)
    colorbar.set_label("Corrélation de Pearson r", fontsize=13)
    colorbar.ax.tick_params(labelsize=11)
    return _save(figure, path)


def build_report(
    ratio_rows: Sequence[Mapping[str, Any]],
    summaries: Sequence[Mapping[str, Any]],
    patient_summaries: Sequence[Mapping[str, Any]],
    body_associations: Sequence[Mapping[str, Any]],
    header_rows: Sequence[Mapping[str, Any]],
) -> str:
    comments_present = sum(bool(row["image_comments_present"]) for row in header_rows)
    parsed = sum(int(row["parsed_dtcf_count"]) for row in header_rows)
    acquisition_keys = {
        (row["dataset_key"], row["timepoint"]) for row in ratio_rows
    }
    cycle_keys = {row["dataset_key"] for row in summaries}
    max_loss = max(
        float(row["planar_global_count_loss_percent"]) for row in ratio_rows
    )
    lines = [
        "RATIOS DU LARGE SPECTRE, GABARIT ET INVENTAIRE DTCF",
        "====================================================",
        "",
        "Definitions",
        "-----------",
        "- Large spectre = somme des quatre fenetres (55-250 keV).",
        "- Photopeak = comptes bruts de la fenetre 208 keV.",
        "- Comptes primaires = photopeak moins estimation TEW. La TEW est appliquee",
        "  separement a AP et PA avec clipping pixel a zero, avant leur combinaison.",
        "- Fenetre inferieure = fenetre de diffuse adjacente sous le photopeak.",
        "- Diffuse general = fenetre large de basse energie (55-166 keV).",
        "- Tous les ratios sont des ratios de comptes totaux du mode choisi; ils ne",
        "  sont pas calcules pixel par pixel.",
        "- Supports compares: image complete et crop longitudinal guide par le Q/SPECT.",
        "- Combinaisons: AP+PA, GM pixel puis somme, et GM globale",
        "  sqrt(somme AP x somme PA).",
        "- Les ratios sont calcules avant correction du temps mort. Le taux large spectre",
        "  sert de mesure observee pour determiner le DTCF et n'est pas lui-meme corrige.",
        "",
        "Resultats descriptifs",
        "---------------------",
        f"- {len(acquisition_keys)} acquisitions, {len(cycle_keys)} cycles, "
        f"{len({row['patient_id'] for row in summaries})} patients.",
    ]
    for support, support_label in COUNT_SUPPORTS:
        for combination, _suffix, combination_label in COUNT_COMBINATIONS:
            selected = _mode_rows(summaries, support, combination)
            cv_photo = [
                float(row["cv_wide_over_photopeak_percent"]) for row in selected
            ]
            cv_primary = [
                float(row["cv_wide_over_primary_percent"]) for row in selected
            ]
            lines.append(
                f"- {support_label}, {combination_label}: CV large/photopeak "
                f"{min(cv_photo):.1f}-{max(cv_photo):.1f}%; CV large/primaire "
                f"{min(cv_primary):.1f}-{max(cv_primary):.1f}%."
            )
    lines.extend(["", "Association au gabarit", "-----------------------"])
    lines.append(
        f"- {len(cycle_keys)} cycles provenant de "
        f"{len({row['patient_id'] for row in patient_summaries})} patients sont affiches."
    )
    for body_field, body_label in BODY_INDICES:
        selected = [
            row
            for row in body_associations
            if row["body_index"] == body_field
            and row["count_support"] == "full"
            and row["count_combination"] == "gm_global"
        ]
        for row in selected:
            lines.append(
                f"- Image complete, GM globale, {row['ratio_label']}, "
                f"{body_label}: r={float(row['pearson_r']):.3f}."
            )
    lines.extend(
        [
            "- Ces correlations par cycle ne sont pas inferentielles: les cycles repetes",
            "  d'un meme patient ne sont pas independants et ne remplacent pas de nouveaux patients.",
            "",
            "DTCF Q/SPECT par FOV",
            "--------------------",
            f"- Series Q/SPECT auditees: {len(header_rows)}.",
            f"- Image Comments presents: {comments_present}.",
            f"- Valeurs DTCF parsees: {parsed}.",
            "- Les exports anonymises actuels ne permettent donc pas d'appliquer les DTCF",
            "  Siemens par FOV. Il faut recuperer les Image Comments non anonymises.",
            f"- Le modele planaire global actuel donne au maximum {max_loss:.1f}% de perte",
            "  estimee; ce n'est pas l'equivalent de la correction locale par FOV suggeree.",
            "",
            "Etape suivante lorsque les DTCF sont disponibles",
            "------------------------------------------------",
            "1. Associer les trois DTCF du Q/SPECT aux trois FOV de chaque timepoint.",
            "2. Reporter les limites physiques des FOV sur l'axe longitudinal planaire.",
            "3. Former l'image primaire AP et PA (photopeak - TEW) avant moyenne geometrique.",
            "4. Multiplier chaque region FOV par son DTCF, sans corriger directement le",
            "   taux large spectre utilise pour determiner le facteur.",
            "5. Refaire une comparaison appariee sans/avec DTCF sur les memes points.",
            "",
            "La correction par trois tiers egaux n'est pas utilisee: les FOV SPECT peuvent",
            "se chevaucher et leur ordre/limites doivent etre confirmes par les metadonnees.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_dtcf_template(
    header_rows: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    rows = []
    for header in header_rows:
        for fov in (1, 2, 3):
            rows.append(
                {
                    "dataset_key": header["dataset_key"],
                    "patient_id": header["patient_id"],
                    "cycle_id": header["cycle_id"],
                    "timepoint": header["timepoint"],
                    "study_date": header["study_date"],
                    "fov_index": fov,
                    "dtcf_from_qspect_image_comments": "",
                    "source_verified": False,
                }
            )
    return _write_csv(path, rows)


def run_analysis(
    output_dir: Path = OUTPUT_DIR,
    master_table: Path = MASTER_TABLE,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    analysis_root = output_dir.parent if output_dir.name == "shared" else output_dir
    datasets, _inventory = generalized.discover_dataset_specs(minimum_pairs=2)
    header_rows, body = qspect_header_inventory(datasets)
    master_rows = _read_csv(master_table)
    ratio_rows = build_ratio_rows(master_rows, body)
    summaries = summarize_cycles(ratio_rows)
    patient_summaries = summarize_patients(summaries)
    body_associations = build_body_association_rows(summaries)
    outputs = {
        "values": _write_csv(
            output_dir / "wide_spectrum_ratio_all_modes_values.csv", ratio_rows
        ),
        "summary": _write_csv(
            output_dir / "wide_spectrum_ratio_all_modes_cycle_summary.csv",
            summaries,
        ),
        "patient_summary": _write_csv(
            output_dir / "wide_spectrum_ratio_patient_summary.csv",
            patient_summaries,
        ),
        "body_associations": _write_csv(
            output_dir / "wide_spectrum_ratio_body_associations.csv",
            body_associations,
        ),
        "header_inventory": _write_csv(output_dir / "qspect_dtcf_header_inventory.csv", header_rows),
        "dtcf_template": write_dtcf_template(
            header_rows, output_dir / "qspect_dtcf_by_fov_template.csv"
        ),
        "ratio_photopeak_time": plot_ratio_modes_vs_time(
            ratio_rows,
            "wide_over_photopeak",
            "Photopeak",
            output_dir / "01_ratio_large_photopeak_six_modes.png",
        ),
        "ratio_primary_time": plot_ratio_modes_vs_time(
            ratio_rows,
            "wide_over_primary",
            "Primary counts (TEW)",
            output_dir / "02_ratio_large_primaire_six_modes.png",
        ),
        "ratio_cv": plot_cycle_cv(
            summaries, output_dir / "03_variabilite_intra_cycle_six_modes.png"
        ),
        "body_photopeak": plot_body_index_modes(
            summaries,
            "mean_wide_over_photopeak",
            "Photopeak",
            "weight_over_height_kg_per_m",
            "Poids / taille (kg/m)",
            output_dir / "04_ratio_large_photopeak_vs_gabarit_six_modes.png",
        ),
        "body_primary": plot_body_index_modes(
            summaries,
            "mean_wide_over_primary",
            "Primary counts (TEW)",
            "weight_over_height_kg_per_m",
            "Poids / taille (kg/m)",
            output_dir / "05_ratio_large_primaire_vs_gabarit_six_modes.png",
        ),
        "body_association_heatmap": plot_body_association_heatmap(
            body_associations,
            output_dir / "06_association_ratios_indices_corporels.png",
        ),
        "ratio_lower_photopeak_time": plot_ratio_modes_vs_time(
            ratio_rows,
            "lower_over_photopeak",
            "Photopeak (Lower scatter numerator)",
            output_dir / "07_ratio_lower_photopeak_six_modes.png",
        ),
        "ratio_lower_general_time": plot_ratio_modes_vs_time(
            ratio_rows,
            "lower_over_general_scatter",
            "General scatter (Lower scatter numerator)",
            output_dir / "08_ratio_lower_general_six_modes.png",
        ),
        "ratio_general_photopeak_time": plot_ratio_modes_vs_time(
            ratio_rows,
            "general_scatter_over_photopeak",
            "Photopeak",
            output_dir / "12_ratio_general_scatter_photopeak_six_modes.png",
            numerator_label="General scatter",
        ),
        "body_lower_photopeak": plot_body_index_modes(
            summaries,
            "mean_lower_over_photopeak",
            "Photopeak (Lower scatter numerator)",
            "weight_over_height_kg_per_m",
            "Poids / taille (kg/m)",
            output_dir / "09_ratio_lower_photopeak_vs_gabarit_six_modes.png",
        ),
        "body_lower_general": plot_body_index_modes(
            summaries,
            "mean_lower_over_general_scatter",
            "General scatter (Lower scatter numerator)",
            "weight_over_height_kg_per_m",
            "Poids / taille (kg/m)",
            output_dir / "10_ratio_lower_general_vs_gabarit_six_modes.png",
        ),
        "effective_sensitivity_weight": plot_effective_sensitivity_vs_weight(
            master_rows,
            body,
            output_dir
            / "11_sensibilite_effective_vs_poids_crop_gm_globale.png",
        ),
    }

    for support, _support_label in COUNT_SUPPORTS:
        for combination, _suffix, _combination_label in COUNT_COMBINATIONS:
            mode_dir = _mode_directory(analysis_root, support, combination)
            data_dir = mode_dir / "data"
            time_dir = mode_dir / "01_tendances_temporelles"
            day0_dir = mode_dir / "03_J0_gabarit"
            all_timepoints_dir = mode_dir / "04_tous_timepoints"
            mode_rows = _mode_rows(ratio_rows, support, combination)
            mode_summaries = _mode_rows(summaries, support, combination)
            mode_patients = _mode_rows(patient_summaries, support, combination)
            mode_associations = _mode_rows(
                body_associations, support, combination
            )
            key_prefix = f"{support}_{combination}"
            outputs[f"{key_prefix}_values"] = _write_csv(
                data_dir / "valeurs_par_timepoint.csv", mode_rows
            )
            outputs[f"{key_prefix}_cycle_summary"] = _write_csv(
                data_dir / "resume_par_cycle.csv", mode_summaries
            )
            outputs[f"{key_prefix}_patient_summary"] = _write_csv(
                data_dir / "resume_par_patient.csv", mode_patients
            )
            outputs[f"{key_prefix}_body_associations"] = _write_csv(
                data_dir / "associations_indices_corporels.csv",
                mode_associations,
            )
            outputs[f"{key_prefix}_photopeak_time"] = plot_mode_ratio_vs_time(
                ratio_rows,
                support,
                combination,
                "wide_over_photopeak",
                "Photopeak",
                time_dir / "01_wide_spectrum_photopeak.png",
            )
            outputs[f"{key_prefix}_primary_time"] = plot_mode_ratio_vs_time(
                ratio_rows,
                support,
                combination,
                "wide_over_primary",
                "Primary counts (TEW)",
                time_dir / "02_wide_spectrum_primary_TEW.png",
            )
            outputs[f"{key_prefix}_lower_photopeak_time"] = (
                plot_mode_ratio_vs_time(
                    ratio_rows,
                    support,
                    combination,
                    "lower_over_photopeak",
                    "Photopeak (Lower scatter numerator)",
                    time_dir / "03_lower_scatter_photopeak.png",
                )
            )
            outputs[f"{key_prefix}_general_photopeak_time"] = (
                plot_mode_ratio_vs_time(
                    ratio_rows,
                    support,
                    combination,
                    "general_scatter_over_photopeak",
                    "Photopeak",
                    time_dir / "04_general_scatter_photopeak.png",
                    numerator_label="General scatter",
                )
            )
            outputs[f"{key_prefix}_weight_day0"] = plot_mode_weight_timepoints(
                ratio_rows,
                support,
                combination,
                day0_dir / "01_ratios_vs_poids.png",
                day0_only=True,
            )
            outputs[f"{key_prefix}_height_day0"] = plot_mode_weight_timepoints(
                ratio_rows,
                support,
                combination,
                day0_dir / "02_ratios_vs_taille.png",
                day0_only=True,
                body_field="height_m",
                body_label="Taille (m)",
            )
            outputs[f"{key_prefix}_weight_height_day0"] = (
                plot_mode_weight_timepoints(
                    ratio_rows,
                    support,
                    combination,
                    day0_dir / "03_ratios_vs_poids_sur_taille.png",
                    day0_only=True,
                    body_field="weight_over_height_kg_per_m",
                    body_label="Poids / taille (kg/m)",
                )
            )
            outputs[f"{key_prefix}_weight_all_timepoints"] = (
                plot_mode_weight_timepoints(
                    ratio_rows,
                    support,
                    combination,
                    all_timepoints_dir / "ratios_vs_poids.png",
                    day0_only=False,
                )
            )
            outputs[f"{key_prefix}_height_all_timepoints"] = (
                plot_mode_weight_timepoints(
                    ratio_rows,
                    support,
                    combination,
                    all_timepoints_dir / "ratios_vs_taille.png",
                    day0_only=False,
                    body_field="height_m",
                    body_label="Taille (m)",
                )
            )
            outputs[f"{key_prefix}_weight_height_all_timepoints"] = (
                plot_mode_weight_timepoints(
                    ratio_rows,
                    support,
                    combination,
                    all_timepoints_dir / "ratios_vs_poids_sur_taille.png",
                    day0_only=False,
                    body_field="weight_over_height_kg_per_m",
                    body_label="Poids / taille (kg/m)",
                )
            )
    report_path = output_dir / "methodologie_et_interpretation.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        build_report(
            ratio_rows,
            summaries,
            patient_summaries,
            body_associations,
            header_rows,
        ),
        encoding="utf-8",
    )
    outputs["report"] = report_path
    return outputs


def main() -> None:
    outputs = run_analysis()
    for label, path in outputs.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
