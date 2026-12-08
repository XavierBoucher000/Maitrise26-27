"""Compare the existing line and pixel hotspot DTCFs on identical planar counts."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from corrections.ct_attenuation import ct_attenuation_correction as ctac
from corrections.dead_time import dead_time, dtcf_two_zone_hotspot as hotspot
from core import figure_layout, planar_processing, study_layout
from quality_control import view_patient_images
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, PowerNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


OUTPUT_DIR = figure_layout.shared_dir(hotspot.__file__)
METHODS = {"pic": "Pic le plus proche", "plancher": "Plancher strict", "continu": "Profil continu"}
GAIN_METHODS = (
    ("global", "", "Global", "o", False),
    ("siemens_fov", "", "Siemens par FOV", "s", False),
    ("ligne", "continu", "Ligne · continu", "^", True),
    ("pixel", "continu", "Pixel · continu", "D", True),
)
GAIN_TABLE_CASE = ("p11", "2026-05__Studies", "Day0")
GAIN_TABLE_FILENAME = "07_tableau_gains_dtcf_p11_mai_j0.png"
COMPACT_GAIN_TABLE_FILENAME = "08_tableau_gains_dtcf_resume_p11_mai_j0.png"
MEAN_GAIN_TABLE_FILENAME = "09_tableau_gains_dtcf_moyens.png"
GAIN_FIELDS = ("count_increase_percent", "ctac_activity_increase_percent")
MONTHS = ("janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août",
          "sept.", "oct.", "nov.", "déc.")


def compare_factors(
    primary: np.ndarray,
    coverage_by_row: np.ndarray,
    siemens_by_row: np.ndarray,
    line_by_row: np.ndarray,
    pixel: np.ndarray,
) -> dict[str, float]:
    """Use each pixel in the union once, including for both overlap metrics."""
    primary = np.asarray(primary, dtype=float)
    if primary.ndim != 2 or pixel.shape != primary.shape:
        raise ValueError("Primary counts and pixel DTCFs must share a planar grid")
    if any(np.shape(x) != (primary.shape[0],)
           for x in (coverage_by_row, siemens_by_row, line_by_row)):
        raise ValueError("One coverage and DTCF value is required per planar row")
    coverage = np.broadcast_to(coverage_by_row[:, None], primary.shape)
    selected = coverage > 0
    reference = np.broadcast_to(siemens_by_row[:, None], primary.shape)
    line = np.broadcast_to(line_by_row[:, None], primary.shape)
    if not all(np.array_equal(np.isfinite(x), selected) for x in (reference, line, pixel)):
        raise ValueError("Line, pixel and Siemens must cover the same union of FOVs")
    if not np.all(np.isfinite(primary[selected])):
        raise ValueError("Non-finite primary counts inside the union of FOVs")
    counts = np.clip(primary[selected], 0.0, None)
    total = float(counts.sum())
    if total <= 0:
        raise ValueError("No primary counts inside the union of FOVs")
    overlap = coverage[selected] > 1
    delta = pixel[selected] - line[selected]
    pct = 100.0 / total
    return {
        "observed_counts": total,
        "counts_overlap": float(counts[overlap].sum()),
        "gain_siemens_pct": float(pct * np.dot(counts, reference[selected] - 1)),
        "gain_line_pct": float(pct * np.dot(counts, line[selected] - 1)),
        "gain_pixel_pct": float(pct * np.dot(counts, pixel[selected] - 1)),
        "net_pixel_minus_line_pp": float(pct * np.dot(counts, delta)),
        "net_from_overlap_pp": float(pct * np.dot(counts[overlap], delta[overlap])),
        "local_abs_difference_pp": float(pct * np.dot(counts, np.abs(delta))),
    }


def compare_ctac_activity(
    primary: np.ndarray, coverage_by_row: np.ndarray, line_by_row: np.ndarray,
    pixel: np.ndarray, attenuation: np.ndarray,
) -> dict[str, float]:
    """Compare integration of the same counts with unit or CT-derived weights."""
    counts = np.asarray(primary, dtype=float)
    if counts.ndim != 2 or pixel.shape != counts.shape or attenuation.shape != counts.shape:
        raise ValueError("Counts, pixel DTCF and CT factors must share a planar grid")
    if coverage_by_row.shape != (counts.shape[0],) or line_by_row.shape != coverage_by_row.shape:
        raise ValueError("One coverage and line factor is required per planar row")
    mask = np.broadcast_to(coverage_by_row[:, None] > 0, counts.shape)
    line = np.broadcast_to(line_by_row[:, None], counts.shape)
    if not all(np.array_equal(np.isfinite(factors), mask) for factors in (line, pixel)):
        raise ValueError("Line and pixel DTCFs must cover the same FOV union")
    base = counts[mask]
    weights = attenuation[mask]
    if np.any(~np.isfinite(base)) or np.any(base < 0.0) or base.sum() <= 0.0:
        raise ValueError("Primary counts must be finite, non-negative and not all zero")
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("CT factors must be finite and positive over the whole comparison support")
    line_factor = line[mask]
    pixel_factor = pixel[mask]
    if np.any(line_factor <= 0.0) or np.any(pixel_factor <= 0.0):
        raise ValueError("DTCFs must be positive")
    line_counts = float(np.dot(base, line_factor))
    pixel_counts = float(np.dot(base, pixel_factor))
    weighted_counts = base * weights
    line_ct = float(np.dot(weighted_counts, line_factor))
    pixel_ct = float(np.dot(weighted_counts, pixel_factor))
    without = float(100 * np.dot(base, pixel_factor - line_factor) / line_counts)
    with_ct = float(100 * np.dot(weighted_counts, pixel_factor - line_factor) / line_ct)
    return {
        "observed_primary_counts": float(base.sum()),
        "ct_weighted_observed_counts": float(weighted_counts.sum()),
        "line_counts": line_counts, "pixel_counts": pixel_counts,
        "line_ctac_counts": line_ct, "pixel_ctac_counts": pixel_ct,
        "pixel_vs_line_no_ctac_percent": without,
        "pixel_vs_line_ctac_percent": with_ct,
        "ctac_interaction_percentage_points": with_ct - without,
    }


def gains_vs_no_dtcf(
    totals: Mapping[str, float], branch: str, dwell: float,
) -> dict[str, float]:
    """Convert the common-support count totals into gains against DTCF = 1."""
    counts_0 = totals["observed_primary_counts"]
    counts_dtcf = totals[f"{branch}_counts"]
    activity_0 = planar_processing.counts_to_activity_mbq(
        totals["ct_weighted_observed_counts"], dwell,
    )
    activity_dtcf = planar_processing.counts_to_activity_mbq(totals[f"{branch}_ctac_counts"], dwell)
    added = activity_dtcf - activity_0
    return {
        "primary_counts_no_dtcf": counts_0,
        "primary_counts_with_dtcf": counts_dtcf,
        "count_increase_percent": 100.0 * (counts_dtcf - counts_0) / counts_0,
        "ctac_activity_no_dtcf_mbq": activity_0,
        "ctac_activity_with_dtcf_mbq": activity_dtcf,
        "ctac_activity_added_mbq": added,
        "ctac_activity_increase_percent": 100.0 * added / activity_0,
        "dtcf_share_of_final_activity_percent": 100.0 * added / activity_dtcf,
    }


def compare_hot_scope(
    primary: np.ndarray, covered: np.ndarray, hot_rows: np.ndarray,
    hot_pixels: np.ndarray, line: np.ndarray, pixel: np.ndarray,
) -> dict[str, float]:
    """Measure mask spillover and correction on one shared hot pixel subset."""
    weights = np.clip(primary, 0.0, None)
    selected_by_line = covered & hot_rows[:, None]
    hot = covered & hot_pixels
    cold = covered & ~hot_pixels
    extra = selected_by_line & cold
    line_weights = float(weights[selected_by_line].sum())
    extra_pct = 100 * float(weights[extra].sum()) / line_weights if line_weights > 0 else np.nan
    line_map = np.broadcast_to(line[:, None], primary.shape)

    def gain(factors: np.ndarray, mask: np.ndarray) -> float:
        local = weights[mask]
        if local.sum() <= 0:
            return float("nan")
        return float(100 * np.average(factors[mask] - 1, weights=local))

    line_hot = gain(line_map, hot)
    pixel_hot = gain(pixel, hot)
    line_cold = gain(line_map, cold)
    pixel_cold = gain(pixel, cold)
    return {
        "hot_line_counts_outside_pixel_mask_pct": extra_pct,
        "gain_line_in_hot_pixels_pct": line_hot,
        "gain_pixel_in_hot_pixels_pct": pixel_hot,
        "delta_in_hot_pixels_pp": pixel_hot - line_hot,
        "delta_outside_hot_pixels_pp": pixel_cold - line_cold,
    }


def iter_cycle_comparisons(
    result: Mapping[str, Any],
) -> Iterator[tuple[dict[str, Any], dict[str, Any] | None]]:
    for line in result["timepoints"]:
        pixel = hotspot.as_pixel_timepoint(line, hotspot_quantile=result["hotspot_quantile"])
        line_factors, line_floor = hotspot.junction_factors(line)
        pixel_factors, pixel_floor = hotspot.junction_factors(pixel)
        primary = line["planar_image"]
        coverage = line["full_fov_coverage"]
        if not np.array_equal(
            np.broadcast_to(coverage[:, None], primary.shape),
            pixel["full_fov_coverage"].reshape(primary.shape),
        ):
            raise ValueError(f"Different FOV geometry for {line['label']}")
        for method in METHODS:
            pixel_map = pixel_factors[method].reshape(primary.shape)
            line_map = line_factors[method]
            covered = np.broadcast_to(coverage[:, None] > 0, primary.shape)
            hot_pixels = pixel["full_hotspot_mask"].reshape(primary.shape)
            hot_rows = line["full_hotspot_mask"]
            row = {
                "patient_id": result["patient_id"], "cycle_id": result["cycle_id"],
                "timepoint": line["label"], "study_date": line["study_date"],
                "method": method,
                **compare_factors(
                    primary, coverage, line["full_fov_step_factors"],
                    line_map, pixel_map,
                ),
                **compare_hot_scope(primary, covered, hot_rows, hot_pixels, line_map, pixel_map),
                "bounded_fovs_line": "/".join(map(str, line_floor["bounded_scans"])),
                "bounded_fovs_pixel": "/".join(map(str, pixel_floor["bounded_scans"])),
            }
            example = (
                {
                    **row, "wide": line["wide_spectrum_image"], "covered": covered,
                    "hot_rows": hot_rows, "hot_pixels": hot_pixels,
                    "delta": 100 * (pixel_map - line_map[:, None]),
                }
                if method == "pic" else None
            )
            yield row, example


def _day(label: str) -> str:
    return label.replace("Day", "J")


def _cycle_label(patient: str, cycle: str) -> str:
    return f"{patient.upper()} · {MONTHS[int(cycle[5:7]) - 1]} {cycle[:4]}"


def _decimal(value: float, _position: int) -> str:
    return f"{value:g}".replace("-", "−").replace(".", ",")


def plot_ctac_activity_comparison(
    records: Sequence[Mapping[str, Any]], output_path: Path,
) -> Path:
    cycles = sorted(
        {(row["patient_id"], row["cycle_id"]) for row in records},
        key=lambda pair: figure_layout.patient_cycle_sort_key(*pair),
    )
    groups = {
        pair: sorted({(row["study_date"], row["timepoint"]) for row in records
                      if (row["patient_id"], row["cycle_id"]) == pair})
        for pair in cycles
    }
    indexed = {
        (row["patient_id"], row["cycle_id"], row["study_date"], row["timepoint"], row["method"]): row
        for row in records
    }
    fields = ("pixel_vs_line_no_ctac_percent", "pixel_vs_line_ctac_percent")
    limit = max(0.05, max(abs(float(row[key])) for row in records for key in fields) * 1.20)
    n_acquisitions = sum(map(len, groups.values()))
    fig, axes = plt.subplots(
        3, 1, figsize=(max(11.5, 0.66 * n_acquisitions + 2), 8.7), sharex=True, sharey=True,
    )
    fig.subplots_adjust(left=0.095, right=0.986, top=0.83, bottom=0.18, hspace=0.37)
    ticks, labels = [], []
    start = 0.0
    for (patient, cycle), days in groups.items():
        color = hotspot.fov_mapping.CYCLE_COLORS.get((patient, cycle), "#333333")
        positions = start + np.arange(len(days), dtype=float)
        for axis, (method, title) in zip(axes, METHODS.items()):
            axis.set_title(title, fontsize=16, fontweight="bold", pad=7)
            values = [
                [float(indexed[(patient, cycle, date, day, method)][key]) for date, day in days]
                for key in fields
            ]
            axis.plot(np.stack((positions - 0.10, positions + 0.10)), np.asarray(values),
                      color=color, alpha=0.40, linewidth=1.15, zorder=2)
            axis.scatter(positions - 0.10, values[0], marker="o", s=43, facecolors="white",
                         edgecolors=color, linewidths=1.6, zorder=3)
            axis.scatter(positions + 0.10, values[1], marker="D", s=42, color=color, zorder=3)
            if start:
                axis.axvline(start - 0.98, color="#dedede", linewidth=0.85, zorder=1)
        axes[-1].text(float(np.mean(positions)), -0.29, _cycle_label(patient, cycle),
                      transform=axes[-1].get_xaxis_transform(), ha="center", va="top",
                      color=color, fontsize=12, fontweight="bold")
        ticks.extend(positions)
        labels.extend(_day(day) for _, day in days)
        start = positions[-1] + 2.0
    for axis in axes:
        axis.axhline(0.0, color="#555555", linewidth=0.9, zorder=1)
        axis.set_ylim(-limit, limit)
        axis.set_xlim(-0.48, ticks[-1] + 0.48)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=12)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        axis.yaxis.set_major_formatter(FuncFormatter(_decimal))
        axis.grid(axis="y", linestyle="--", alpha=0.24)
    axes[-1].set_xticks(ticks, labels)
    fig.supylabel("Écart d’activité : DTCF pixel vs ligne (%)", x=0.022, fontsize=16)
    fig.suptitle("L’atténuation change-t-elle l’écart entre DTCF par ligne et par pixel ?",
                 y=0.98, fontsize=21, fontweight="bold")
    fig.legend(handles=[
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#444444",
               markeredgewidth=1.6, linestyle="none", label="Sans correction d’atténuation"),
        Line2D([], [], marker="D", color="#444444", linestyle="none", label="Avec correction d’atténuation CT"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.927), frameon=False, ncol=2, fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_dtcf_gains(records: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    """Show counts and CTAC activity gains on the same support and percentage scale."""
    cycles = sorted(
        {(row["patient_id"], row["cycle_id"]) for row in records},
        key=lambda pair: figure_layout.patient_cycle_sort_key(*pair),
    )
    groups = {
        pair: sorted({(row["study_date"], row["timepoint"]) for row in records
                      if (row["patient_id"], row["cycle_id"]) == pair})
        for pair in cycles
    }
    indexed = {
        (row["patient_id"], row["cycle_id"], row["study_date"], row["timepoint"],
         row["dtcf_method"], row["variant"]): row for row in records
    }
    fields = ("count_increase_percent", "ctac_activity_increase_percent")
    shown = {
        (method, variant) for method, variant, _, _, _ in GAIN_METHODS
    }
    maximum = max(float(row[field]) for row in records for field in fields
                  if (row["dtcf_method"], row["variant"]) in shown)
    fig, axes = plt.subplots(2, 1, figsize=(max(12, 0.65 * sum(map(len, groups.values())) + 2.3), 8.0),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.81, bottom=0.18, hspace=0.28)
    ticks, labels = [], []
    start = 0.0
    width = 0.19
    for (patient, cycle), days in groups.items():
        color = hotspot.fov_mapping.CYCLE_COLORS.get((patient, cycle), "#333333")
        positions = start + np.arange(len(days), dtype=float)
        for axis, field in zip(axes, fields):
            for i, (method, variant, _, marker, fill) in enumerate(GAIN_METHODS):
                values = [float(indexed[(patient, cycle, date, day, method, variant)][field]) for date, day in days]
                axis.scatter(positions + (i - 1.5) * width, values, marker=marker, s=53,
                             facecolors=color if fill else "white", edgecolors=color,
                             linewidths=1.5, zorder=3)
            if start:
                axis.axvline(start - 0.97, color="#dedede", linewidth=0.85, zorder=1)
        axes[-1].text(float(np.mean(positions)), -0.23, _cycle_label(patient, cycle),
                      transform=axes[-1].get_xaxis_transform(), ha="center", va="top",
                      color=color, fontsize=12, fontweight="bold")
        ticks.extend(positions)
        labels.extend(_day(day) for _, day in days)
        start = positions[-1] + 2.0
    for axis, title in zip(axes, ("Comptes primaires après TEW", "Activité estimée après CTAC")):
        axis.set_title(title, fontsize=17, fontweight="bold", pad=9)
        axis.axhline(0.0, color="#555555", linewidth=0.95, zorder=1)
        axis.set(xlim=(-0.52, ticks[-1] + 0.52), ylim=(-0.035 * maximum, max(0.05, 1.12 * maximum)))
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=12)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        axis.yaxis.set_major_formatter(FuncFormatter(_decimal))
        axis.grid(axis="y", linestyle="--", alpha=0.24)
    axes[-1].set_xticks(ticks, labels)
    fig.supylabel("Hausse relative au cas sans DTCF (%)", x=0.022, fontsize=16)
    fig.suptitle("Effet de la correction du temps mort sur les comptes et l’activité",
                 y=0.975, fontsize=21, fontweight="bold")
    handles = [
        Line2D([], [], marker=marker, markerfacecolor="#414141" if filled else "white",
               markeredgecolor="#414141", markeredgewidth=1.5, linestyle="none", label=label)
        for _, _, label, marker, filled in GAIN_METHODS
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.913),
               frameon=False, ncol=4, fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _format_gain_range(values: Sequence[float]) -> str:
    low, high = (f"{value:+.2f}".replace(".", ",") for value in (min(values), max(values)))
    return low if low == high else f"{low} à {high}"


def plot_dtcf_gain_table(
    records: Sequence[Mapping[str, Any]], output_path: Path, *,
    case: tuple[str, str, str] = GAIN_TABLE_CASE,
    compact: bool = False,
) -> Path:
    patient, cycle, day = case
    selected = [row for row in records if (row["patient_id"], row["cycle_id"], row["timepoint"]) == case]
    by_method = {(row["dtcf_method"], row["variant"]): row for row in selected}
    methods = [("global", "", "Global"), ("siemens_fov", "", "Siemens par FOV")]
    methods += [
        (method, variant, f"{label} · {METHODS[variant].lower()}")
        for variant in ("continu", "pic", "plancher")
        for method, label in (("ligne", "Ligne"), ("pixel", "Pixel"))
    ]
    if len(selected) != len(methods) or set(by_method) != {(method, variant) for method, variant, _ in methods}:
        raise ValueError(f"Missing or duplicate DTCF methods for {case}")

    headers = ["Méthode DTCF", "Gain de comptes\nTEW (%)", "Gain d’activité\nCTAC (%)"]

    data = [("Sans DTCF (référence)", "0,00", "0,00")]
    if not compact:
        headers += ["MBq ajoutés", "Part de l’activité\nfinale (%)"]
        data[0] += ("0", "0,00")
    for method, variant, label in methods:
        if compact and (method == "ligne" or variant in ("pic", "plancher")):
            continue
        row = by_method[method, variant]
        gains = tuple(_format_gain_range([float(row[field])]) for field in GAIN_FIELDS)
        if compact:
            data.append((label, *gains))
        else:
            data.append((
                label, *gains,
                f"{float(row['ctac_activity_added_mbq']):+.0f}",
                f"{float(row['dtcf_share_of_final_activity_percent']):.2f}".replace(".", ","),
            ))
    if compact:
        two_zone_gains = []
        for field in GAIN_FIELDS:
            values = [float(by_method["pixel", variant][field]) for variant in ("pic", "plancher")]
            two_zone_gains.append(_format_gain_range(values))
        data.append(("Pixel · deux zones", *two_zone_gains))

    return _draw_gain_table(
        data, headers, output_path,
        title="Hausse des comptes et de l’activité selon le DTCF",
        subtitle=f"{_cycle_label(patient, cycle)} · {_day(day)} · même crop",
        figsize=(9.2, 4.2) if compact else (12.7, 6.2),
        widths=[0.44, 0.28, 0.28] if compact else [0.35, 0.16, 0.17, 0.14, 0.18],
    )


def plot_mean_dtcf_gain_table(
    records: Sequence[Mapping[str, Any]], output_path: Path, *,
    example_case: tuple[str, str, str] | None = None,
) -> Path:
    """Average the matched gains, optionally adding a single acquisition for comparison."""
    methods = [
        ("Global", (("global", ""),)),
        ("Siemens par FOV", (("siemens_fov", ""),)),
        ("Pixel · profil continu", (("pixel", "continu"),)),
        ("Pixel · deux zones", (("pixel", "pic"), ("pixel", "plancher"))),
    ]
    expected = {method for _, variants in methods for method in variants}
    cases: dict[tuple[str, str, str, str], dict[tuple[str, str], Mapping[str, Any]]] = {}
    for row in records:
        method = (row["dtcf_method"], row["variant"])
        if method not in expected:
            continue
        key = (row["patient_id"], row["cycle_id"], row["timepoint"], row["study_date"])
        acquisition = cases.setdefault(key, {})
        if method in acquisition:
            raise ValueError(f"Duplicate DTCF method for {key}: {method}")
        acquisition[method] = row
    if not cases or any(set(acquisition) != expected for acquisition in cases.values()):
        raise ValueError("The mean DTCF table requires all displayed methods for each acquisition")

    j0 = [acquisition for key, acquisition in cases.items() if key[2] == "Day0"]
    overall = list(cases.values())
    available_groups = [j0, overall]
    headers = [
        "Méthode DTCF",
        "Comptes TEW\nJ0 (%)",
        "Activité CTAC\nJ0 (%)",
        "Comptes TEW\nTous les jours (%)",
        "Activité CTAC\nTous les jours (%)",
    ]
    if example_case is not None:
        example = [acquisition for key, acquisition in cases.items() if key[:3] == example_case]
        if len(example) != 1:
            raise ValueError(f"Expected one acquisition for {example_case}, found {len(example)}")
        available_groups.insert(0, example)
        patient, cycle, day = example_case
        label = f"{_cycle_label(patient, cycle).rsplit(' ', 1)[0]} · {_day(day)}"
        headers[1:1] = [f"Comptes TEW\n{label} (%)", f"Activité CTAC\n{label} (%)"]
        headers[-2:] = ["Comptes TEW\nEnsemble (%)", "Activité CTAC\nEnsemble (%)"]
    data = [(
        "Sans DTCF (référence)",
        *("0,00" if group else "—" for group in available_groups for _ in GAIN_FIELDS),
    )]
    for label, variants in methods:
        cells = []
        for group in available_groups:
            for field in GAIN_FIELDS:
                means = [
                    float(np.mean([float(acquisition[variant][field]) for acquisition in group]))
                    for variant in variants
                ] if group else []
                cells.append(_format_gain_range(means) if means else "—")
        data.append((label, *cells))
    return _draw_gain_table(
        data, headers, output_path,
        title=("Gains de comptes et d’activité selon le DTCF" if example_case is not None
               else "Gains moyens de comptes et d’activité selon le DTCF"),
        subtitle=f"Moyenne par acquisition · J0 (n = {len(j0)}) · Tous les jours (n = {len(overall)})",
        figsize=(15.5, 4.2) if example_case is not None else (12.7, 4.2),
        widths=[0.22] + [0.13] * 6 if example_case is not None else [0.28, 0.18, 0.18, 0.18, 0.18],
    )


def _draw_gain_table(
    data: Sequence[tuple[str, ...]],
    headers: Sequence[str],
    output_path: Path,
    *,
    title: str,
    subtitle: str,
    figsize: tuple[float, float],
    widths: Sequence[float],
) -> Path:
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    table = ax.table(
        cellText=data,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        bbox=[0.0, 0.0, 1.0, 0.90],
        colWidths=widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    for (row, _), cell in table.get_celld().items():
        cell.set_linewidth(0.7)
        cell.set_facecolor("#E6E6E6" if row == 0 else "#F8F8F8")
        if row == 0:
            cell.set_text_props(weight="bold", color="#111111")
    ax.set_title(title, fontsize=21, fontweight="bold", pad=10)
    ax.text(
        0.5, 0.96, subtitle,
        ha="center", va="center", fontsize=14, transform=ax.transAxes,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def run_ctac_comparison(data_dir: Path, metadata: Path, output_dir: Path) -> list[dict[str, Any]]:
    """Re-use the current profile crop, hotspot maps and planar CTAC conversion."""
    records = []
    gain_rows = []
    qc = []
    for dataset in study_layout.discover_cycles(data_dir):
        print(f"CTAC × DTCF : {dataset.patient}/{dataset.cycle}", flush=True)
        try:
            cycle = hotspot.analyze_cycle(
                dataset.planar_dir, dataset.qspect_dir, dataset.patient, dataset.cycle,
                metadata_path=metadata, include_planar_rate_metadata=True,
            )
        except (ValueError, OSError) as exc:
            qc.append({"patient_id": dataset.patient, "cycle_id": dataset.cycle,
                       "status": "cycle_dtcf_unavailable", "detail": str(exc)})
            continue
        qc.extend(row for row in cycle["qc_rows"] if row.get("status") != "complete")
        for line in cycle["timepoints"]:
            identity = {"patient_id": dataset.patient, "cycle_id": dataset.cycle,
                        "timepoint": line["label"], "study_date": line["study_date"]}
            try:
                ct = view_patient_images.load_ct_for_qspect_day(
                    dataset.qspect_dir, {"acquisition_datetime": line["qspect_acquisition_datetime"]},
                    require_same_day=True,
                )
            except (ValueError, OSError) as exc:
                qc.append({**identity, "status": "ct_unavailable", "detail": str(exc)})
                continue
            primary = line["planar_image"]
            crop = slice(int(line["crop_top"]), int(line["crop_bottom"]))
            weights = ctac.apply_ct_attenuation_correction_to_crop(primary[crop], ct)["ct_factor_resized"]
            ct_description = ct["series_description"]
            del ct
            pixel = hotspot.as_pixel_timepoint(line, hotspot_quantile=cycle["hotspot_quantile"])
            line_factors, _ = hotspot.junction_factors(line)
            pixel_factors, _ = hotspot.junction_factors(pixel)
            coverage = line["full_fov_coverage"]
            dwell = float(line["local_dwell_time_s"])
            gain_metadata = {
                **identity, "local_dwell_time_s": dwell,
                "camera_sensitivity_cps_per_mbq": planar_processing.CAMERA_SENSITIVITY_CPS_PER_MBQ,
                "ct_series_description": ct_description, "ct_conversion": ctac.DEFAULT_CT_CONVERSION_METHOD,
                "crop_top": crop.start, "crop_bottom": crop.stop,
            }
            # The global factor is calculated from the original wide spectrum,
            # but, like the other methods, applied on the shared crop/FOV support.
            try:
                global_dtcf, _ = dead_time.dead_time_correction_factor(
                    float(line["global_rwo_mean_cps"]), planar_processing.DEAD_TIME_TAU_US,
                    max_calibrated_rwo_cps=planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS,
                )
            except ValueError as exc:
                qc.append({**identity, "status": "invalid_global_dtcf", "detail": str(exc)})
                global_dtcf = None
            if global_dtcf is not None:
                by_fov = line["full_fov_step_factors"][crop]
                if np.ndim(by_fov) == 1:
                    by_fov = np.broadcast_to(by_fov[:, None], primary[crop].shape)
                common_totals = compare_ctac_activity(
                    primary[crop], coverage[crop], np.where(coverage[crop] > 0, global_dtcf, np.nan),
                    by_fov, weights,
                )
                for name, branch in (("global", "line"), ("siemens_fov", "pixel")):
                    gain_rows.append({
                        **gain_metadata, "dtcf_method": name, "variant": "",
                        **gains_vs_no_dtcf(common_totals, branch, dwell),
                    })
            for method in METHODS:
                metrics = compare_ctac_activity(
                    primary[crop], coverage[crop], line_factors[method][crop],
                    pixel_factors[method].reshape(primary.shape)[crop], weights,
                )
                records.append({
                    **identity, "method": method, "ct_series_description": ct_description,
                    "ct_conversion": ctac.DEFAULT_CT_CONVERSION_METHOD,
                    "crop_top": crop.start, "crop_bottom": crop.stop, **metrics,
                })
                # Exclude an acquisition from the four-method figure and CSV
                # when its global correction is unavailable, without losing 05.
                if global_dtcf is not None:
                    for name, branch in (("ligne", "line"), ("pixel", "pixel")):
                        gain_rows.append({
                            **gain_metadata, "dtcf_method": name, "variant": method,
                            **gains_vs_no_dtcf(metrics, branch, dwell),
                        })
    output_dir.mkdir(parents=True, exist_ok=True)
    hotspot._write_csv(output_dir / "controle_ctac_dtcf.csv", qc)
    if not records:
        raise ValueError("Aucune acquisition avec CT du même jour et DTCF utilisable")
    hotspot._write_csv(output_dir / "comparaison_dtcf_ligne_pixel_ctac.csv", records)
    plot_ctac_activity_comparison(records, output_dir / "05_ecart_activite_ligne_pixel_avec_sans_ctac.png")
    if gain_rows:
        hotspot._write_csv(output_dir / "gains_dtcf_vs_sans_correction.csv", gain_rows)
        plot_dtcf_gains(gain_rows, output_dir / "06_gains_comptes_et_activite_vs_sans_dtcf.png")
        plot_mean_dtcf_gain_table(gain_rows, output_dir / MEAN_GAIN_TABLE_FILENAME)
        if any((row["patient_id"], row["cycle_id"], row["timepoint"]) == GAIN_TABLE_CASE for row in gain_rows):
            plot_dtcf_gain_table(gain_rows, output_dir / GAIN_TABLE_FILENAME)
            plot_dtcf_gain_table(gain_rows, output_dir / COMPACT_GAIN_TABLE_FILENAME, compact=True)
    (output_dir / "methodologie_dtcf_ctac.txt").write_text(
        "Comparer 100 × (A_pixel / A_ligne − 1) sans et avec correction d’atténuation.\n"
        "Même image de comptes primaires TEW en GM pixel et même support : intersection\n"
        "du crop par profil avec l’union des FOV, sans compter deux fois les chevauchements.\n"
        "Sans CTAC : A ∝ somme(C_i D_i). Avec CTAC : A ∝ somme(C_i D_i F_CT,i). Le dwell et\n"
        "la sensibilité caméra sont identiques entre ligne et pixel et s’annulent dans le ratio.\n"
        "Les sommes C_i D_i F_CT,i sont des comptes pondérés, pas des MBq.\n"
        "Les poids viennent d’un CT/ACCT du même jour selon la priorité du pipeline CTAC.\n"
        "Conversion et redimensionnement de la carte CT standard du projet; la correspondance\n"
        "géométrique pixel à pixel reste approximative. Aucun CT d’un autre jour n’est substitué.\n"
        "Une valeur positive indique plus d’activité avec le DTCF pixel qu’avec le DTCF ligne.\n"
        "Ce test mesure un effet sur la somme, pas une amélioration de l’exactitude clinique.\n\n"
        "Figure 06 et gains_dtcf_vs_sans_correction.csv : même support pour les quatre méthodes.\n"
        "Référence : sans DTCF (D_i = 1), en gardant TEW dans les deux panneaux et CTAC\n"
        "uniquement dans le panneau activité. Gain de comptes = 100 × (C_corr / C_0 − 1).\n"
        "Gain d’activité = 100 × (A_corr / A_0 − 1), avec A = somme(C_i D_i F_CT,i) / (dwell × sensibilité).\n"
        "La part de l'activité finale attribuable au DTCF, rapportée uniquement dans le CSV,\n"
        "est 100 × (A_corr − A_0) / A_corr : le dénominateur est différent du gain relatif.\n"
        "Le DTCF global utilise les quatre fenêtres et tau = 0,632 µs. Le DTCF Siemens est\n"
        "appliqué par FOV. La figure montre le profil continu pour ligne et pixel; le CSV\n"
        "contient aussi le plancher strict et le pic le plus proche. Aucune calibration sur\n"
        "l’activité Q/SPECT n’est ajustée pour ces comparaisons.\n",
        encoding="utf-8",
    )
    return records


def plot_comparison(
    records: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    metric: str,
) -> Path:
    """Draw paired gains or contrasts for every acquired day, grouped by cycle."""
    cycles = sorted(
        {(r["patient_id"], r["cycle_id"]) for r in records},
        key=lambda pair: figure_layout.patient_cycle_sort_key(*pair),
    )
    if metric == "gain":
        styles = (
            ("gain_siemens_pct", "Siemens par FOV", "s", False),
            ("gain_line_pct", "Ligne — continu", "o", False),
            ("gain_pixel_pct", "Pixel — continu", "^", True),
        )
        title = "Effet du temps mort sur les comptes primaires"
        ylabel = "Hausse des comptes primaires (%)"
    else:
        styles = tuple(
            (method, name, marker, fill)
            for (method, name), marker, fill in zip(METHODS.items(), ("o", "s", "^"), (False, False, True))
        )
        if metric == "net_pixel_minus_line_pp":
            title = "Effet du passage de la ligne au pixel sur le total"
            ylabel = "Écart net pixel − ligne (points de %)"
        elif metric == "local_abs_difference_pp":
            title = "Écart local entre les corrections par ligne et par pixel"
            ylabel = "Écart absolu pondéré (points de %)"
        else:
            raise ValueError(f"Unknown metric: {metric}")
    groups = {
        cycle: sorted({(r["study_date"], r["timepoint"]) for r in records
                       if (r["patient_id"], r["cycle_id"]) == cycle})
        for cycle in cycles
    }
    by_day = {
        (r["patient_id"], r["cycle_id"], r["study_date"], r["timepoint"], r["method"]): r
        for r in records
    }
    size = sum(map(len, groups.values()))
    fig, ax = plt.subplots(figsize=(max(10.5, 0.61 * size + 2.2), 5.7))
    ax.axhline(0, color="#424242", linewidth=1.0, zorder=1)
    labels, ticks = [], []
    start = 0.0
    for (patient, cycle), days in groups.items():
        color = hotspot.fov_mapping.CYCLE_COLORS.get((patient, cycle), "#333333")
        positions = start + np.arange(len(days), dtype=float)
        xmid = (positions[0] + positions[-1]) / 2.0
        ax.text(xmid, -0.14, _cycle_label(patient, cycle), ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=12, fontweight="bold", color=color)
        if start:
            ax.axvline(start - 0.93, color="#DBDBDB", linewidth=0.85, zorder=1)
        for i, (field, _name, marker, filled) in enumerate(styles):
            y = [
                by_day[(patient, cycle, date, label, "continu")][field] if metric == "gain"
                else by_day[(patient, cycle, date, label, field)][metric]
                for date, label in days
            ]
            edge = "#383838" if field == "gain_siemens_pct" else color
            ax.scatter(positions + (i - 1) * 0.24, y, marker=marker, s=63,
                       facecolors=edge if filled else "white", edgecolors=edge,
                       linewidths=1.6, zorder=3)
        ticks.extend(positions)
        labels.extend(_day(label) for _date, label in days)
        start = positions[-1] + 1.85
    handles = [
        Line2D([], [], linestyle="none", marker=marker, markersize=8,
               markeredgecolor="#333333", markerfacecolor="#333333" if filled else "white",
               markeredgewidth=1.5, label=name)
        for _field, name, marker, filled in styles
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.14),
              frameon=False, ncol=3, fontsize=12)
    ax.set_title(title, fontsize=21, fontweight="bold", pad=51)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.set_xticks(ticks, labels)
    ax.tick_params(labelsize=12)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(FuncFormatter(_decimal))
    if metric == "gain":
        ax.set_ylim(bottom=0)
    elif metric == "local_abs_difference_pp":
        # Leave enough room to see the full markers of near-zero values.
        ax.set_ylim(bottom=-0.035 * ax.get_ylim()[1])
    ax.margins(x=0.035)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.21, top=0.77)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_hot_scope(example: Mapping[str, Any], output_path: Path) -> Path:
    """Separate the binary hotspot selection from the fitted correction."""
    wide = example["wide"]
    covered = example["covered"]
    support = wide >= 0.01 * float(np.max(wide))
    visible = covered & support
    hot_pixels = example["hot_pixels"]
    hot_rows = example["hot_rows"][:, None]
    rows, cols = np.where(visible)
    if not rows.size:
        raise ValueError("No visible emission inside the mapped FOVs")
    figure = plt.figure(figsize=(12.2, 7.1))
    grid = figure.add_gridspec(
        1, 4, left=0.06, right=0.88, bottom=0.17, top=0.78, wspace=0.21,
        width_ratios=(1, 1, 1, 0.07),
    )
    axes = [figure.add_subplot(grid[0, i]) for i in range(3)]
    power = PowerNorm(gamma=0.55, vmin=0, vmax=float(np.quantile(wide[visible], 0.995)))
    for ax, name in zip(axes, ("Sélection par ligne", "Sélection par pixel", "Différence de correction")):
        ax.imshow(wide, cmap="gray", norm=power, interpolation="nearest")
        ax.set_xlim(cols.min() - 10.5, cols.max() + 10.5)
        ax.set_ylim(rows.max() + 10.5, rows.min() - 10.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=17, fontweight="bold", pad=13)

    region_colors = ListedColormap(("#E69F00", "#C72955"))
    line_selection = np.where(hot_pixels, 2, 1)
    pixel_selection = np.full(wide.shape, 2)
    for ax, labels, keep in (
        (axes[0], line_selection, visible & hot_rows),
        (axes[1], pixel_selection, visible & hot_pixels),
    ):
        ax.imshow(np.ma.masked_where(~keep, labels), cmap=region_colors, vmin=0.5,
                  vmax=2.5, alpha=0.83, interpolation="nearest")
    delta = example["delta"]
    vmax = max(0.1, float(np.max(np.abs(delta[visible]))))
    overlay = axes[2].imshow(
        np.ma.masked_where(~visible, delta),
        cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax),
        interpolation="nearest",
    )
    bar = figure.colorbar(overlay, cax=figure.add_subplot(grid[0, 3]))
    bar.set_label("Pixel − ligne (points de %)", fontsize=14)
    bar.ax.tick_params(labelsize=12)
    bar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    bar.ax.yaxis.set_major_formatter(FuncFormatter(_decimal))
    figure.suptitle("La sélection par ligne s’étend au-delà des pixels chauds",
                    fontsize=22, fontweight="bold", y=0.96)
    cycle = _cycle_label(example["patient_id"], example["cycle_id"])
    figure.text(0.5, 0.897, f"{cycle} · {_day(example['timepoint'])} · pic le plus proche",
                ha="center", fontsize=14)
    figure.legend(handles=[
        Patch(facecolor="#C72955", label="Pixels du masque chaud"),
        Patch(facecolor="#E69F00", label="Pixels sélectionnés par la ligne seulement"),
    ], loc="lower center", bbox_to_anchor=(0.36, 0.095), frameon=False, ncol=2, fontsize=12)
    hot_before = f"{example['gain_line_in_hot_pixels_pct']:.2f}".replace(".", ",")
    hot_after = f"{example['gain_pixel_in_hot_pixels_pct']:.2f}".replace(".", ",")
    center = lambda ax: (ax.get_position().x0 + ax.get_position().x1) / 2
    figure.text(center(axes[0]), 0.052,
                f"{float(example['hot_line_counts_outside_pixel_mask_pct']):.0f} % des comptes des lignes chaudes\nhors du masque pixel",
                ha="center", va="center", fontsize=12)
    figure.text(center(axes[2]), 0.052,
                f"Pixels chauds : {hot_before} % → {hot_after} %",
                ha="center", va="center", fontsize=12)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def run(data_dir: Path, metadata: Path, output_dir: Path) -> list[dict[str, Any]]:
    records = []
    qc = []
    example = None
    for dataset in study_layout.discover_cycles(data_dir):
        result = hotspot.analyze_cycle(
            dataset.planar_dir, dataset.qspect_dir, dataset.patient, dataset.cycle,
            metadata_path=metadata,
        )
        for row, candidate in iter_cycle_comparisons(result):
            records.append(row)
            if candidate is not None and np.isfinite(candidate["delta_in_hot_pixels_pp"]):
                if example is None or candidate["delta_in_hot_pixels_pp"] > example["delta_in_hot_pixels_pp"]:
                    example = candidate
        qc.extend(result["qc_rows"])
        print(f"{dataset.patient}/{dataset.cycle} : {len(result['timepoints'])} acquisitions", flush=True)
    if not records:
        raise ValueError("Aucune acquisition avec DTCF utilisable")
    output_dir.mkdir(parents=True, exist_ok=True)
    hotspot._write_csv(output_dir / "comparaison_dtcf_ligne_pixel.csv", records)
    hotspot._write_csv(output_dir / "controle_timepoints.csv", qc)
    for metric, name in (
        ("gain", "01_hausse_comptes_siemens_ligne_pixel.png"),
        ("net_pixel_minus_line_pp", "02_ecart_net_pixel_moins_ligne.png"),
        ("local_abs_difference_pp", "03_ecart_local_ligne_pixel.png"),
    ):
        plot_comparison(records, output_dir / name, metric=metric)
    if example is not None:
        plot_hot_scope(example, output_dir / "04_selection_zone_chaude_ligne_vs_pixel.png")
    (output_dir / "methodologie_comparaison.txt").write_text(
        "Comparaison appariée sur les mêmes comptes primaires planaires (TEW), "
        "restreinte à l'union des FOV Siemens. Chaque pixel est compté une fois, "
        "y compris dans les chevauchements. Aucun filtre d'intensité d'affichage "
        "n'est appliqué à ce calcul.\n"
        "Pour un facteur D_i et des comptes C_i, gain (%) = 100 × somme[C_i (D_i − 1)] "
        "/ somme[C_i]. La référence Siemens par FOV utilise la moyenne des facteurs "
        "dans les zones de chevauchement.\n"
        "L'écart net est le gain pixel moins le gain ligne, en points de pourcentage. "
        "L'écart absolu local moyenne |D_pixel − D_ligne|, pondéré par C_i puis "
        "multiplié par 100. Il met en évidence les redistributions qui s'annulent "
        "dans le total.\n"
        "Les trois variantes reprennent les facteurs des figures ligne et pixel "
        "avec les réglages par défaut du modèle. Elles reproduisent les cibles "
        "régionales par construction; cette comparaison ne valide pas une carte locale.\n"
        "Figure de sélection : exemple qui maximise la hausse moyenne sur les pixels "
        "chauds en passant de ligne à pixel (variante « pic le plus proche »). "
        "L'orange indique les pixels d'une ligne chaude absents du masque chaud pixel; "
        "sa proportion est pondérée par les comptes des lignes chaudes couvertes. "
        "Le seuil d'affichage du large spectre ne change ni ce calcul ni les facteurs. "
        "Le dernier panneau représente la différence des cartes après ajustement, "
        "et non la différence des masques. Les pixels hors masque chaud peuvent "
        "conserver une correction de fond.\n",
        encoding="utf-8",
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=study_layout.DATA_DIR)
    parser.add_argument("--metadata", type=Path, default=hotspot.fov_mapping.DEFAULT_DTCF_METADATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ctac-only", action="store_true",
                       help="Compare the relative activity with and without planar CT attenuation weights.")
    group.add_argument("--gain-table-only", action="store_true",
                       help="Render the P11 May J0 example from the existing gains CSV in the output directory.")
    group.add_argument("--compact-gain-table-only", action="store_true",
                       help="Render only the concise P11 May J0 gains table from the existing CSV.")
    group.add_argument("--mean-gain-table-only", action="store_true",
                       help="Render only the mean gains table from the existing CSV.")
    args = parser.parse_args()
    if args.gain_table_only or args.compact_gain_table_only or args.mean_gain_table_only:
        with (args.output_dir / "gains_dtcf_vs_sans_correction.csv").open(newline="", encoding="utf-8") as source:
            records = list(csv.DictReader(source))
        if args.mean_gain_table_only:
            plot_mean_dtcf_gain_table(records, args.output_dir / MEAN_GAIN_TABLE_FILENAME)
        else:
            compact = args.compact_gain_table_only
            filename = COMPACT_GAIN_TABLE_FILENAME if compact else GAIN_TABLE_FILENAME
            plot_dtcf_gain_table(records, args.output_dir / filename, compact=compact)
    elif args.ctac_only:
        run_ctac_comparison(args.data_dir, args.metadata, args.output_dir)
    else:
        run(args.data_dir, args.metadata, args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
