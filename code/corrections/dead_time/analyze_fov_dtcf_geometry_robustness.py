"""Audit FOV geometry and the robustness of the exploratory FOV-DTCF map.

The baseline map is produced by :mod:`crop_alignment.planar_fov_dtcf_map`.
This module does not invent missing FOVs or DTCFs.  It answers two narrower
quality-control questions for every complete timepoint:

1. Do Scan 1/2/3 cover the registered planar crop without a longitudinal gap,
   in the expected superior-to-inferior order?
2. How much do corrected primary counts change if the complete row map is
   displaced by a few planar rows, or if overlap rows use the minimum/maximum
   rather than the arithmetic-mean DTCF?

The perturbations are sensitivity analyses, not alternative corrections.  The
mean-overlap, zero-displacement map remains the reference implementation.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from core import figure_layout, study_layout
from crop_alignment import planar_fov_dtcf_map as fov_mapping


OUTPUT_DIR = figure_layout.shared_dir(__file__)
GEOMETRY_CSV = OUTPUT_DIR / "controle_geometrie_fov.csv"
ROBUSTNESS_CSV = OUTPUT_DIR / "robustesse_detaillee_dtcf_fov.csv"
ROBUSTNESS_SUMMARY_CSV = OUTPUT_DIR / "resume_robustesse_dtcf_fov.csv"
INCOMPLETE_CSV = OUTPUT_DIR / "timepoints_incomplets_dtcf_fov.csv"
FOV_DETAILS_CSV = OUTPUT_DIR / "details_geometrie_fov.csv"
GEOMETRY_FIGURE = OUTPUT_DIR / "01_couverture_geometrique_fov.png"
ROBUSTNESS_FIGURE = OUTPUT_DIR / "02_robustesse_frontieres_et_chevauchements.png"
GRADUAL_OVERLAP_FIGURE = OUTPUT_DIR / "03_transition_graduelle_chevauchements.png"
REPORT_PATH = OUTPUT_DIR / "methodologie_et_resultats.txt"
GEOMETRY_EXPLANATION_PATH = OUTPUT_DIR / "explication_geometrie_et_chevauchements_fov.txt"

SHIFT_ROWS = (-5, -2, -1, 1, 2, 5)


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


def overlap_strategy_row_map(
    mapped_fovs: Sequence[Mapping[str, Any]],
    dtcf_values: Sequence[float],
    planar_rows: int,
    crop_top: int,
    crop_bottom: int,
    strategy: str,
) -> np.ndarray:
    """Build a row map with a selected rule in rows shared by two FOVs.

    ``linear_transition`` moves continuously from the DTCF of the superior FOV
    to that of the inferior FOV across their shared rows.  It is an exploratory
    sensitivity model; the Siemens reconstruction weights are not available.
    """
    if strategy not in {"mean", "minimum", "maximum", "linear_transition"}:
        raise ValueError(f"Unknown overlap strategy: {strategy}")
    if len(mapped_fovs) != len(dtcf_values):
        raise ValueError("One DTCF is required for every FOV")
    stack = np.full((len(mapped_fovs), planar_rows), np.nan, dtype=float)
    for index, (mapped, value) in enumerate(zip(mapped_fovs, dtcf_values)):
        top = int(mapped["row_top"])
        bottom = int(mapped["row_bottom"])
        stack[index, top:bottom] = float(value)
    coverage = np.sum(np.isfinite(stack), axis=0)
    if np.any(coverage[crop_top:crop_bottom] == 0):
        raise ValueError("At least one crop row has no FOV coverage")
    factors = np.full(planar_rows, np.nan, dtype=float)
    with np.errstate(all="ignore"):
        if strategy == "mean":
            factors[crop_top:crop_bottom] = np.nanmean(
                stack[:, crop_top:crop_bottom], axis=0
            )
        elif strategy == "minimum":
            factors[crop_top:crop_bottom] = np.nanmin(
                stack[:, crop_top:crop_bottom], axis=0
            )
        elif strategy == "maximum":
            factors[crop_top:crop_bottom] = np.nanmax(
                stack[:, crop_top:crop_bottom], axis=0
            )
        else:
            factors[crop_top:crop_bottom] = np.nanmean(
                stack[:, crop_top:crop_bottom], axis=0
            )
            ordered = sorted(
                zip(mapped_fovs, dtcf_values),
                key=lambda item: float(item[0]["row_top_float"]),
            )
            for (upper, upper_value), (lower, lower_value) in zip(
                ordered[:-1], ordered[1:]
            ):
                overlap_top = max(
                    int(upper["row_top"]), int(lower["row_top"])
                )
                overlap_bottom = min(
                    int(upper["row_bottom"]), int(lower["row_bottom"])
                )
                overlap_size = overlap_bottom - overlap_top
                if overlap_size <= 0:
                    continue
                if overlap_size == 1:
                    transition = np.asarray(
                        [0.5 * (float(upper_value) + float(lower_value))]
                    )
                else:
                    transition = np.linspace(
                        float(upper_value),
                        float(lower_value),
                        overlap_size,
                        endpoint=True,
                    )
                factors[overlap_top:overlap_bottom] = transition
    return factors


def shifted_row_map(
    row_factors: np.ndarray,
    crop_top: int,
    crop_bottom: int,
    shift_rows: int,
) -> np.ndarray:
    """Translate a complete crop map, padding its edges with the nearest value."""
    factors = np.asarray(row_factors, dtype=float)
    crop = factors[crop_top:crop_bottom]
    if crop.size == 0 or np.any(~np.isfinite(crop)):
        raise ValueError("The baseline crop map must be complete and finite")
    source = np.clip(
        np.arange(crop.size, dtype=int) - int(shift_rows), 0, crop.size - 1
    )
    shifted = factors.copy()
    shifted[crop_top:crop_bottom] = crop[source]
    return shifted


def geometry_metrics(timepoint: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize coverage, overlap, order, and frame-of-reference consistency."""
    crop_top = int(timepoint["crop_top"])
    crop_bottom = int(timepoint["crop_bottom"])
    coverage = np.asarray(timepoint["coverage_count"], dtype=int)[
        crop_top:crop_bottom
    ]
    mapped = list(timepoint["mapped_fovs"])
    crop_rows = int(coverage.size)
    gap_rows = int(np.sum(coverage == 0))
    exclusive_rows = int(np.sum(coverage == 1))
    overlap_rows = int(np.sum(coverage >= 2))
    triple_rows = int(np.sum(coverage >= 3))
    centers = [
        0.5 * (float(row["row_top_float"]) + float(row["row_bottom_float"]))
        for row in mapped
    ]
    ordered = all(first < second for first, second in zip(centers[:-1], centers[1:]))
    frame_uids = {
        str(row["fov"].frame_of_reference_uid)
        for row in mapped
        if str(row["fov"].frame_of_reference_uid)
    }
    dimensions = np.asarray(
        [float(row["fov"].longitudinal_dimension_mm) for row in mapped],
        dtype=float,
    )
    return {
        "crop_rows": crop_rows,
        "gap_rows": gap_rows,
        "gap_percent": 100.0 * gap_rows / crop_rows,
        "exclusive_rows": exclusive_rows,
        "exclusive_percent": 100.0 * exclusive_rows / crop_rows,
        "overlap_rows": overlap_rows,
        "overlap_percent": 100.0 * overlap_rows / crop_rows,
        "triple_overlap_rows": triple_rows,
        "maximum_coverage_count": int(np.max(coverage)),
        "scan_order_valid": bool(ordered),
        "frame_of_reference_consistent": len(frame_uids) <= 1,
        "frame_of_reference_uid_count": len(frame_uids),
        "raw_union_length_mm": float(mapped[0]["raw_union_length_mm"]),
        "mean_fov_length_mm": float(np.mean(dimensions)),
        "fov_length_range_mm": float(np.ptp(dimensions)),
    }


def _effective_dtcf(
    image: np.ndarray,
    factors: np.ndarray,
    crop_top: int,
    crop_bottom: int,
) -> float:
    return float(
        fov_mapping.count_correction_metrics(
            image, factors, crop_top, crop_bottom
        )["effective_count_dtcf"]
    )


def robustness_rows(timepoint: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Evaluate map displacement and overlap-assignment perturbations."""
    image = np.asarray(timepoint["planar_image"], dtype=float)
    crop_top = int(timepoint["crop_top"])
    crop_bottom = int(timepoint["crop_bottom"])
    baseline = np.asarray(timepoint["row_factors"], dtype=float)
    baseline_dtcf = _effective_dtcf(image, baseline, crop_top, crop_bottom)
    variants: list[tuple[str, str, float, np.ndarray]] = [
        ("reference", "mean overlap; 0-row shift", 0.0, baseline)
    ]
    for shift in SHIFT_ROWS:
        variants.append(
            (
                "registration_shift",
                f"shift {shift:+d} rows",
                float(shift),
                shifted_row_map(baseline, crop_top, crop_bottom, shift),
            )
        )
    for strategy in ("minimum", "maximum", "linear_transition"):
        label = {
            "minimum": "minimum DTCF in overlaps",
            "maximum": "maximum DTCF in overlaps",
            "linear_transition": "linear transition across overlaps",
        }[strategy]
        variants.append(
            (
                "overlap_strategy",
                label,
                np.nan,
                overlap_strategy_row_map(
                    timepoint["mapped_fovs"],
                    timepoint["dtcf_values"],
                    image.shape[0],
                    crop_top,
                    crop_bottom,
                    strategy,
                ),
            )
        )
    output = []
    for family, label, parameter, factors in variants:
        effective = _effective_dtcf(image, factors, crop_top, crop_bottom)
        output.append(
            {
                "variant_family": family,
                "variant": label,
                "parameter_rows": parameter,
                "effective_dtcf": effective,
                "baseline_effective_dtcf": baseline_dtcf,
                "relative_corrected_count_change_percent": 100.0
                * (effective / baseline_dtcf - 1.0),
            }
        )
    return output


def analyze_all_cycles() -> dict[str, list[dict[str, Any]]]:
    geometry: list[dict[str, Any]] = []
    robustness: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    fov_details: list[dict[str, Any]] = []
    for dataset in study_layout.discover_cycles():
        result = fov_mapping.analyze_cycle(
            dataset.planar_dir,
            dataset.qspect_dir,
            dataset.patient,
            dataset.cycle,
        )
        cycle_label = fov_mapping.cycle_display_label(
            dataset.patient, dataset.cycle
        )
        for row in result["qc_table"]:
            if str(row["status"]) != "complete":
                incomplete.append({**row, "cycle_label": cycle_label})
        for timepoint in result["timepoints"]:
            common = {
                "patient_id": result["patient_id"],
                "cycle_id": result["cycle_id"],
                "cycle_label": cycle_label,
                "timepoint": timepoint["label"],
                "study_date": timepoint["study_date"],
            }
            geometry.append({**common, **geometry_metrics(timepoint)})
            robustness.extend(
                {**common, **row} for row in robustness_rows(timepoint)
            )
            for mapped in timepoint["mapped_fovs"]:
                fov = mapped["fov"]
                fov_details.append(
                    {
                        **common,
                        "scan_index": int(fov.scan_index),
                        "acquisition_time": str(fov.acquisition_time),
                        "image_position_patient": "\\".join(
                            f"{value:.6f}" for value in fov.position_mm
                        ),
                        "image_orientation_patient": "\\".join(
                            f"{value:.9f}"
                            for value in fov.image_orientation_patient
                        ),
                        "field_of_view_shape": str(fov.field_of_view_shape),
                        "field_of_view_dimensions_mm": "\\".join(
                            f"{value:.3f}"
                            for value in fov.field_of_view_dimensions_mm
                        ),
                        "longitudinal_direction": "\\".join(
                            f"{value:.6f}"
                            for value in fov.longitudinal_direction
                        ),
                        "longitudinal_dimension_mm": float(
                            fov.longitudinal_dimension_mm
                        ),
                        "inferior_coordinate_mm": float(
                            fov.inferior_coordinate_mm
                        ),
                        "superior_coordinate_mm": float(
                            fov.superior_coordinate_mm
                        ),
                        "raw_union_inferior_mm": float(
                            mapped["raw_union_inferior_mm"]
                        ),
                        "raw_union_superior_mm": float(
                            mapped["raw_union_superior_mm"]
                        ),
                        "raw_union_length_mm": float(
                            mapped["raw_union_length_mm"]
                        ),
                        "crop_top": int(timepoint["crop_top"]),
                        "crop_bottom": int(timepoint["crop_bottom"]),
                        "planar_row_top_float": float(mapped["row_top_float"]),
                        "planar_row_bottom_float": float(
                            mapped["row_bottom_float"]
                        ),
                        "planar_row_top": int(mapped["row_top"]),
                        "planar_row_bottom": int(mapped["row_bottom"]),
                        "frame_of_reference_uid": str(
                            fov.frame_of_reference_uid
                        ),
                        "series_dir": str(fov.series_dir),
                    }
                )
    geometry.sort(
        key=lambda row: (
            figure_layout.patient_cycle_sort_key(
                str(row["patient_id"]), str(row["cycle_id"])
            ),
            str(row["study_date"]),
        )
    )
    order = {
        (row["patient_id"], row["cycle_id"], row["timepoint"]): index
        for index, row in enumerate(geometry)
    }
    robustness.sort(
        key=lambda row: (
            order[(row["patient_id"], row["cycle_id"], row["timepoint"])],
            str(row["variant_family"]),
            str(row["variant"]),
        )
    )
    fov_details.sort(
        key=lambda row: (
            figure_layout.patient_cycle_sort_key(
                str(row["patient_id"]), str(row["cycle_id"])
            ),
            str(row["study_date"]),
            int(row["scan_index"]),
        )
    )
    return {
        "geometry": geometry,
        "robustness": robustness,
        "incomplete": incomplete,
        "fov_details": fov_details,
    }


def summarize_robustness(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["patient_id"]),
            str(row["cycle_id"]),
            str(row["timepoint"]),
        )
        grouped.setdefault(key, []).append(row)
    output = []
    for group in grouped.values():
        first = group[0]
        shifts = [
            float(row["relative_corrected_count_change_percent"])
            for row in group
            if row["variant_family"] == "registration_shift"
        ]
        overlaps = [
            float(row["relative_corrected_count_change_percent"])
            for row in group
            if row["variant_family"] == "overlap_strategy"
        ]
        extreme_overlaps = [
            float(row["relative_corrected_count_change_percent"])
            for row in group
            if row["variant"]
            in {"minimum DTCF in overlaps", "maximum DTCF in overlaps"}
        ]
        gradual = next(
            (
                float(row["relative_corrected_count_change_percent"])
                for row in group
                if row["variant"] == "linear transition across overlaps"
            ),
            float("nan"),
        )
        all_values = shifts + overlaps
        output.append(
            {
                "patient_id": first["patient_id"],
                "cycle_id": first["cycle_id"],
                "cycle_label": first["cycle_label"],
                "timepoint": first["timepoint"],
                "study_date": first["study_date"],
                "maximum_absolute_shift_effect_percent": max(
                    abs(value) for value in shifts
                ),
                "maximum_absolute_overlap_effect_percent": max(
                    abs(value) for value in overlaps
                ),
                "maximum_absolute_minmax_overlap_effect_percent": max(
                    abs(value) for value in extreme_overlaps
                ),
                "linear_transition_effect_percent": gradual,
                "maximum_absolute_effect_percent": max(
                    abs(value) for value in all_values
                ),
                "minimum_effect_percent": min(all_values),
                "maximum_effect_percent": max(all_values),
            }
        )
    return output


def _x_labels(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return [
        f"{row['cycle_label']}\n{row['timepoint']}" for row in rows
    ]


def _cycle_groups(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[tuple[str, str], list[Mapping[str, Any]]]]:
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


def plot_geometry(
    rows: Sequence[Mapping[str, Any]], path: Path = GEOMETRY_FIGURE
) -> Path:
    if not rows:
        raise ValueError("No complete FOV geometry is available")
    groups = _cycle_groups(rows)
    x = np.arange(len(groups), dtype=float)
    exclusive = np.asarray(
        [
            np.mean([float(row["exclusive_percent"]) for row in group])
            for _key, group in groups
        ]
    )
    overlaps = np.asarray(
        [
            np.mean([float(row["overlap_percent"]) for row in group])
            for _key, group in groups
        ]
    )
    gaps = np.asarray(
        [
            np.mean([float(row["gap_percent"]) for row in group])
            for _key, group in groups
        ]
    )
    colors = [
        fov_mapping.CYCLE_COLORS.get(key, "#777777")
        for key, _group in groups
    ]
    figure, axis = plt.subplots(
        figsize=(13.0, 7.4),
        facecolor="white",
        layout="constrained",
    )
    axis.bar(
        x,
        exclusive,
        color=colors,
        alpha=0.62,
        edgecolor="#333333",
        linewidth=0.7,
    )
    axis.bar(
        x,
        overlaps,
        bottom=exclusive,
        color=colors,
        hatch="///",
        edgecolor="#333333",
        linewidth=0.7,
    )
    axis.bar(
        x,
        gaps,
        bottom=exclusive + overlaps,
        color="#D55E00",
        edgecolor="#333333",
        linewidth=0.7,
    )
    axis.set_xticks(
        x,
        [str(group[0]["cycle_label"]) for _key, group in groups],
        fontsize=12,
    )
    axis.set_ylabel("Proportion des lignes du crop (%)", fontsize=15)
    axis.set_ylim(0.0, 108.0)
    axis.tick_params(axis="y", labelsize=13)
    axis.grid(axis="y", linestyle="--", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        handles=[
            Patch(
                facecolor="#777777",
                alpha=0.62,
                edgecolor="#333333",
                label="Couverture par un seul FOV",
            ),
            Patch(
                facecolor="#AAAAAA",
                hatch="///",
                edgecolor="#333333",
                label="Chevauchement de deux FOV",
            ),
            Patch(
                facecolor="#D55E00",
                edgecolor="#333333",
                label="Lignes sans couverture",
            ),
        ],
        frameon=False,
        fontsize=12,
        ncol=3,
        loc="upper center",
    )
    for position, overlap, gap in zip(x, overlaps, gaps):
        axis.text(
            position,
            101.0,
            f"{overlap:.1f} % chev.\n{gap:.0f} % trou",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    axis.set_title(
        "Couverture géométrique du crop par les trois FOV",
        fontsize=21,
        fontweight="bold",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def plot_robustness(
    summary: Sequence[Mapping[str, Any]], path: Path = ROBUSTNESS_FIGURE
) -> Path:
    if not summary:
        raise ValueError("No robustness result is available")
    groups = _cycle_groups(summary)
    x = np.arange(len(groups), dtype=float)
    shift = np.asarray(
        [
            max(
                float(row["maximum_absolute_shift_effect_percent"])
                for row in group
            )
            for _key, group in groups
        ]
    )
    overlap = np.asarray(
        [
            max(
                float(row["maximum_absolute_overlap_effect_percent"])
                for row in group
            )
            for _key, group in groups
        ]
    )
    colors = [
        fov_mapping.CYCLE_COLORS.get(key, "#777777")
        for key, _group in groups
    ]
    width = 0.38
    figure, axis = plt.subplots(
        figsize=(13.0, 7.4),
        facecolor="white",
        layout="constrained",
    )
    bars_shift = axis.bar(
        x - width / 2,
        shift,
        width=width,
        color=colors,
        alpha=0.62,
        edgecolor="#333333",
        linewidth=0.7,
    )
    bars_overlap = axis.bar(
        x + width / 2,
        overlap,
        width=width,
        color=colors,
        hatch="///",
        edgecolor="#333333",
        linewidth=0.7,
    )
    axis.bar_label(
        bars_shift,
        labels=[f"{value:.3f}" for value in shift],
        padding=3,
        fontsize=10,
    )
    axis.bar_label(
        bars_overlap,
        labels=[f"{value:.3f}" for value in overlap],
        padding=3,
        fontsize=10,
    )
    axis.set_xticks(
        x,
        [str(group[0]["cycle_label"]) for _key, group in groups],
        fontsize=12,
    )
    axis.set_ylabel(
        "Variation absolue maximale des comptes corrigés (%)", fontsize=15
    )
    axis.tick_params(axis="y", labelsize=13)
    axis.grid(axis="y", linestyle="--", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        handles=[
            Patch(
                facecolor="#777777",
                alpha=0.62,
                edgecolor="#333333",
                label="Translation de la carte jusqu’à ±5 lignes",
            ),
            Patch(
                facecolor="#AAAAAA",
                hatch="///",
                edgecolor="#333333",
                label="Stratégies min./max./graduelle dans les chevauchements",
            ),
        ],
        frameon=False,
        fontsize=12,
        ncol=2,
        loc="upper center",
    )
    axis.set_title(
        "Robustesse de la correction aux limites des FOV",
        fontsize=21,
        fontweight="bold",
    )
    maximum = max(float(np.max(shift)), float(np.max(overlap)))
    axis.set_ylim(0.0, max(0.05, maximum * 1.30))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def plot_gradual_overlap_effect(
    summary: Sequence[Mapping[str, Any]],
    path: Path = GRADUAL_OVERLAP_FIGURE,
) -> Path:
    """Show the signed count effect of a linear DTCF blend in overlaps."""
    if not summary:
        raise ValueError("No gradual-overlap result is available")
    groups = _cycle_groups(summary)
    figure, axis = plt.subplots(
        figsize=(13.0, 7.4),
        facecolor="white",
        layout="constrained",
    )
    maximum_absolute = 0.0
    for group_index, (key, group) in enumerate(groups):
        values = np.asarray(
            [float(row["linear_transition_effect_percent"]) for row in group],
            dtype=float,
        )
        offsets = (
            np.asarray([0.0])
            if values.size == 1
            else np.linspace(-0.18, 0.18, values.size)
        )
        color = fov_mapping.CYCLE_COLORS.get(key, "#777777")
        axis.scatter(
            group_index + offsets,
            values,
            s=72,
            color=color,
            edgecolor="#222222",
            linewidth=0.7,
            zorder=3,
        )
        mean_value = float(np.mean(values))
        axis.hlines(
            mean_value,
            group_index - 0.27,
            group_index + 0.27,
            color=color,
            linewidth=3.0,
            zorder=2,
        )
        maximum_absolute = max(maximum_absolute, float(np.max(np.abs(values))))
        for x_value, value, row in zip(group_index + offsets, values, group):
            axis.annotate(
                str(row["timepoint"]),
                (x_value, value),
                xytext=(0, 7 if value >= 0.0 else -14),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
    axis.axhline(0.0, color="#333333", linewidth=1.0)
    axis.set_xticks(
        np.arange(len(groups), dtype=float),
        [str(group[0]["cycle_label"]) for _key, group in groups],
        fontsize=12,
    )
    axis.set_ylabel(
        "Δ comptes corrigés vs moyenne constante (%)",
        fontsize=15,
    )
    axis.tick_params(axis="y", labelsize=13)
    axis.grid(axis="y", linestyle="--", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title(
        "Transition graduelle du DTCF dans les chevauchements",
        fontsize=20,
        fontweight="bold",
    )
    limit = max(0.001, maximum_absolute * 1.45)
    axis.set_ylim(-limit, limit)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def write_fov_geometry_explanation(
    details: Sequence[Mapping[str, Any]],
    path: Path = GEOMETRY_EXPLANATION_PATH,
) -> Path:
    """Document the raw DICOM geometry and every derived planar boundary."""
    grouped: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for row in details:
        key = (
            str(row["patient_id"]),
            str(row["cycle_id"]),
            str(row["timepoint"]),
            str(row["study_date"]),
        )
        grouped.setdefault(key, []).append(row)

    lines = [
        "DETAIL DE LA GEOMETRIE ET DES CHEVAUCHEMENTS DES FOV",
        "=====================================================",
        "",
        "Origine des informations",
        "-------------------------",
        "Pour chaque série TOMO WB-Scan 1/2/3, les valeurs brutes proviennent de",
        "DetectorInformationSequence dans le DICOM:",
        "- ImagePositionPatient: point de départ physique du FOV, en mm;",
        "- ImageOrientationPatient: deux vecteurs directeurs du rectangle;",
        "- FieldOfViewDimensions: dimensions physiques du rectangle, en mm;",
        "- FrameOfReferenceUID: repère spatial commun aux trois acquisitions.",
        "",
        "La direction longitudinale est le vecteur d'orientation dont la composante",
        "absolue selon z est la plus grande. La dimension située au même indice dans",
        "FieldOfViewDimensions devient la longueur longitudinale L.",
        "",
        "Calcul des limites physiques",
        "-----------------------------",
        "p_fin = p_debut + L * u_longitudinal",
        "z_inferieur = min(z_debut, z_fin)",
        "z_superieur = max(z_debut, z_fin)",
        "",
        "Conversion d'une coordonnée z vers une ligne du crop planaire",
        "--------------------------------------------------------------",
        "r(z) = crop_top + (z_union_sup - z) / longueur_union * hauteur_crop",
        "Les limites entières sont obtenues avec floor en haut et ceil en bas.",
        "L'union complète des trois FOV est associée à toute la hauteur du crop;",
        "aucun ajustement anatomique séparé n'est effectué pour chaque FOV.",
        "",
    ]

    for key, rows in grouped.items():
        patient_id, cycle_id, timepoint, study_date = key
        ordered = sorted(rows, key=lambda row: int(row["scan_index"]))
        first = ordered[0]
        crop_top = int(first["crop_top"])
        crop_bottom = int(first["crop_bottom"])
        lines.extend(
            [
                f"{patient_id.upper()} | {cycle_id} | {timepoint} | {study_date}",
                "-" * 72,
                (
                    f"Crop planaire: {crop_top}:{crop_bottom} "
                    f"({crop_bottom - crop_top} lignes)"
                ),
                (
                    "Union physique: "
                    f"{float(first['raw_union_inferior_mm']):.3f} à "
                    f"{float(first['raw_union_superior_mm']):.3f} mm; "
                    f"longueur = {float(first['raw_union_length_mm']):.3f} mm"
                ),
                f"FrameOfReferenceUID: {first['frame_of_reference_uid']}",
                "",
            ]
        )
        for row in ordered:
            lines.extend(
                [
                    f"Scan {int(row['scan_index'])}",
                    f"  AcquisitionTime: {row['acquisition_time']}",
                    f"  ImagePositionPatient: [{row['image_position_patient']}]",
                    f"  ImageOrientationPatient: [{row['image_orientation_patient']}]",
                    f"  FieldOfViewShape: {row['field_of_view_shape']}",
                    (
                        "  FieldOfViewDimensions [mm]: "
                        f"[{row['field_of_view_dimensions_mm']}]"
                    ),
                    (
                        "  Direction longitudinale retenue: "
                        f"[{row['longitudinal_direction']}]"
                    ),
                    (
                        "  Longueur longitudinale: "
                        f"{float(row['longitudinal_dimension_mm']):.3f} mm"
                    ),
                    (
                        "  Intervalle z calculé: "
                        f"{float(row['inferior_coordinate_mm']):.3f} à "
                        f"{float(row['superior_coordinate_mm']):.3f} mm"
                    ),
                    (
                        "  Lignes planaires continues: "
                        f"{float(row['planar_row_top_float']):.3f} à "
                        f"{float(row['planar_row_bottom_float']):.3f}"
                    ),
                    (
                        "  Lignes planaires utilisées: "
                        f"{int(row['planar_row_top'])}:{int(row['planar_row_bottom'])}"
                    ),
                    "",
                ]
            )
        for first_scan, second_scan in zip(ordered[:-1], ordered[1:]):
            physical_overlap = max(
                0.0,
                min(
                    float(first_scan["superior_coordinate_mm"]),
                    float(second_scan["superior_coordinate_mm"]),
                )
                - max(
                    float(first_scan["inferior_coordinate_mm"]),
                    float(second_scan["inferior_coordinate_mm"]),
                ),
            )
            row_overlap = max(
                0,
                min(
                    int(first_scan["planar_row_bottom"]),
                    int(second_scan["planar_row_bottom"]),
                )
                - max(
                    int(first_scan["planar_row_top"]),
                    int(second_scan["planar_row_top"]),
                ),
            )
            lines.append(
                f"Chevauchement Scan {int(first_scan['scan_index'])}–"
                f"{int(second_scan['scan_index'])}: "
                f"{physical_overlap:.3f} mm; {row_overlap} lignes planaires"
            )
        lines.extend(["", ""])

    lines.extend(
        [
            "Limite méthodologique",
            "---------------------",
            "Les longueurs, positions relatives et chevauchements proviennent du DICOM.",
            "La position absolue de l'union sur le planaire dépend toutefois du crop par",
            "corrélation des profils, car le planaire ne fournit pas une origine patient",
            "absolue directement exploitable.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_report(
    geometry: Sequence[Mapping[str, Any]],
    summary: Sequence[Mapping[str, Any]],
    incomplete: Sequence[Mapping[str, Any]],
    path: Path = REPORT_PATH,
) -> Path:
    gaps = [int(row["gap_rows"]) for row in geometry]
    invalid_order = [row for row in geometry if not bool(row["scan_order_valid"])]
    invalid_uid = [
        row for row in geometry if not bool(row["frame_of_reference_consistent"])
    ]
    max_shift = max(
        (float(row["maximum_absolute_shift_effect_percent"]) for row in summary),
        default=float("nan"),
    )
    max_overlap = max(
        (
            float(row["maximum_absolute_minmax_overlap_effect_percent"])
            for row in summary
        ),
        default=float("nan"),
    )
    max_gradual = max(
        (
            abs(float(row["linear_transition_effect_percent"]))
            for row in summary
        ),
        default=float("nan"),
    )
    lines = [
        "CONTROLE GEOMETRIQUE ET ROBUSTESSE DE LA CARTE FOV-DTCF",
        "=========================================================",
        "",
        "Méthode",
        "-------",
        "- Référence: carte FOV-DTCF avec moyenne arithmétique dans les chevauchements.",
        "- Géométrie: couverture, chevauchement, ordre Scan 1/2/3 et UID de repère.",
        "- Translation testée: -5, -2, -1, +1, +2 et +5 lignes planaires.",
        "- Chevauchements: comparaison de la moyenne avec le minimum et le maximum.",
        "- Transition graduelle: interpolation linéaire du DTCF supérieur vers",
        "  le DTCF inférieur sur les lignes partagées par deux FOV.",
        "- Aucun FOV ou DTCF manquant n'est estimé.",
        "",
        "Résultats globaux",
        "------------------",
        f"Timepoints complets analysés: {len(geometry)}",
        f"Timepoints incomplets conservés au tableau QC: {len(incomplete)}",
        f"Nombre maximal de lignes sans couverture: {max(gaps, default=0)}",
        f"Ordres Scan 1/2/3 invalides: {len(invalid_order)}",
        f"Incohérences FrameOfReferenceUID: {len(invalid_uid)}",
        f"Effet maximal d'une translation ±5 lignes: {max_shift:.4f} %",
        f"Effet maximal du choix min./max. en chevauchement: {max_overlap:.4f} %",
        f"Effet maximal de la transition graduelle: {max_gradual:.4f} %",
        "",
        "Interprétation",
        "--------------",
        "Ces perturbations mesurent la sensibilité numérique de la correction à la",
        "cartographie des FOV. Elles ne valident pas physiquement l'emploi des DTCF",
        "Q/SPECT sur un balayage planaire.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run() -> dict[str, Path]:
    results = analyze_all_cycles()
    summary = summarize_robustness(results["robustness"])
    outputs = {
        "geometry_csv": _write_csv(GEOMETRY_CSV, results["geometry"]),
        "robustness_csv": _write_csv(ROBUSTNESS_CSV, results["robustness"]),
        "summary_csv": _write_csv(ROBUSTNESS_SUMMARY_CSV, summary),
        "incomplete_csv": _write_csv(INCOMPLETE_CSV, results["incomplete"]),
        "fov_details_csv": _write_csv(
            FOV_DETAILS_CSV, results["fov_details"]
        ),
        "geometry_figure": plot_geometry(results["geometry"]),
        "robustness_figure": plot_robustness(summary),
        "gradual_overlap_figure": plot_gradual_overlap_effect(summary),
        "geometry_explanation": write_fov_geometry_explanation(
            results["fov_details"]
        ),
        "report": write_report(
            results["geometry"], summary, results["incomplete"]
        ),
    }
    return outputs


def main() -> None:
    for label, path in run().items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
