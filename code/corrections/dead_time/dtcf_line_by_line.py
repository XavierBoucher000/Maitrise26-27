"""Exploratory line-by-line planar dead-time correction constrained by FOV DTCFs.

The scalar paralyzable model is evaluated on a smoothed wide-spectrum profile
of the planar whole-body acquisition.  Three regional scale parameters are
then optimized so that the primary-count-weighted mean correction inside each
mapped SPECT FOV reproduces its Siemens DTCF.

This is an interpolation of the available FOV information, not an independent
line-by-line calibration.  The output must therefore be treated as an
exploratory sensitivity analysis until a moving-source or line-rate calibration
is available.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from core import dicom_loader, figure_layout, planar_processing, qspect_processing
from crop_alignment import planar_fov_dtcf_map as fov_mapping
from corrections.ct_attenuation import attenuation_correction as ac
from corrections.dead_time import dead_time


OUTPUT_DIR = figure_layout.patient_cycle_dir(__file__)
SUMMARY_CSV = OUTPUT_DIR / "dtcf_line_by_line_summary.csv"
FOV_QC_CSV = OUTPUT_DIR / "dtcf_line_by_line_fov_qc.csv"
ROW_PROFILE_CSV = OUTPUT_DIR / "dtcf_line_by_line_profiles.csv"
TIMEPOINT_QC_CSV = OUTPUT_DIR / "dtcf_line_by_line_timepoint_qc.csv"
SIMPLE_FOV_VALIDATION_CSV = OUTPUT_DIR / "dtcf_simple_fov_validation.csv"
SIMPLE_HOTSPOT_CSV = OUTPUT_DIR / "dtcf_simple_baseline_hotspots.csv"
PROFILE_FIGURE = OUTPUT_DIR / "01_dtcf_line_by_line_profiles.png"
COUNT_FIGURE = OUTPUT_DIR / "02_global_fov_line_count_effect.png"
SIMPLE_FOV_VALIDATION_FIGURE = OUTPUT_DIR / "03_fov_mean_validation.png"
SIMPLE_HOTSPOT_FIGURE = OUTPUT_DIR / "04_baseline_vs_central_hotspots.png"
REPORT_PATH = OUTPUT_DIR / "methodologie_et_limites.txt"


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


def equivalent_rwo_from_dtcf(dtcf: float, tau_us: float) -> float:
    """Invert ``1 = DTCF * exp(-DTCF * RWo * tau)`` for ``RWo``."""
    factor = float(dtcf)
    tau_seconds = float(tau_us) * 1e-6
    if not np.isfinite(factor) or factor < 1.0:
        raise ValueError("dtcf must be finite and >= 1")
    if not np.isfinite(tau_seconds) or tau_seconds <= 0.0:
        raise ValueError("tau_us must be finite and > 0")
    if np.isclose(factor, 1.0):
        return 0.0
    return float(np.log(factor) / (factor * tau_seconds))


def _dtcf_array(rates_cps: np.ndarray, tau_us: float) -> np.ndarray:
    """Evaluate the project's scalar global DTCF function for an array."""
    rates = np.asarray(rates_cps, dtype=float)
    output = np.empty_like(rates)
    iterator = np.nditer(rates, flags=["multi_index"])
    for value in iterator:
        output[iterator.multi_index] = dead_time.dead_time_correction_factor(
            float(value),
            tau_us,
            max_calibrated_rwo_cps=(
                planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS
            ),
        )[0]
    return output


def wide_spectrum_row_profile(
    images: Sequence[Mapping[str, Any]],
    *,
    smoothing_sigma_rows: float = 3.0,
) -> np.ndarray:
    """Return the smoothed raw AP/PA arithmetic-mean 4-window row profile.

    AP and PA are summed over the four dead-time monitoring windows before the
    arithmetic mean is taken.  The profile is used only for its relative
    longitudinal distribution; its absolute scale is fitted to FOV DTCFs.
    """
    groups = planar_processing.group_ap_pa_by_energy(list(images))
    view_images: dict[str, np.ndarray] = {}
    for view in ("AP", "PA"):
        missing = [
            energy
            for energy in planar_processing.DEAD_TIME_WIDE_WINDOW_ENERGIES
            if view not in groups.get(energy, {})
        ]
        if missing:
            raise ValueError(
                f"Missing {view} wide-spectrum window(s): {', '.join(missing)}"
            )
        arrays = [
            np.asarray(groups[energy][view]["image"], dtype=float)
            for energy in planar_processing.DEAD_TIME_WIDE_WINDOW_ENERGIES
        ]
        if any(array.shape != arrays[0].shape for array in arrays[1:]):
            raise ValueError(f"The {view} energy windows do not share one shape")
        view_images[view] = np.sum(arrays, axis=0)
    if view_images["AP"].shape != view_images["PA"].shape:
        raise ValueError("AP and PA wide-spectrum images do not share one shape")
    wide_image = 0.5 * (view_images["AP"] + view_images["PA"])
    profile = np.sum(np.clip(wide_image, 0.0, None), axis=1)
    if smoothing_sigma_rows > 0.0:
        profile = gaussian_filter1d(
            profile.astype(float), float(smoothing_sigma_rows), mode="nearest"
        )
    if not np.all(np.isfinite(profile)) or float(np.sum(profile)) <= 0.0:
        raise ValueError("The wide-spectrum row profile is empty or invalid")
    return profile


def _row_factor_from_scales(
    log_scales: np.ndarray,
    base_rates: np.ndarray,
    coverage: np.ndarray,
    tau_us: float,
) -> np.ndarray:
    per_fov = np.full_like(base_rates, np.nan, dtype=float)
    for index in range(base_rates.shape[0]):
        valid = np.isfinite(base_rates[index])
        per_fov[index, valid] = _dtcf_array(
            base_rates[index, valid] * np.exp(log_scales[index]), tau_us
        )
    factors = np.full(base_rates.shape[1], np.nan, dtype=float)
    valid_rows = coverage > 0
    factors[valid_rows] = np.nanmean(per_fov[:, valid_rows], axis=0)
    return factors


def fit_linewise_dtcf_profile(
    wide_profile: np.ndarray,
    primary_image: np.ndarray,
    mapped_fovs: Sequence[Mapping[str, Any]],
    dtcf_values: Sequence[float],
    crop_top: int,
    crop_bottom: int,
    *,
    tau_us: float = planar_processing.DEAD_TIME_TAU_US,
) -> dict[str, Any]:
    """Fit a smooth line DTCF profile to the three regional Siemens targets."""
    profile = np.asarray(wide_profile, dtype=float)
    primary = np.asarray(primary_image, dtype=float)
    if primary.ndim != 2 or profile.shape != (primary.shape[0],):
        raise ValueError("wide_profile must contain one value per primary-image row")
    if len(mapped_fovs) != len(dtcf_values) or len(mapped_fovs) == 0:
        raise ValueError("One DTCF is required for every mapped FOV")
    if crop_top < 0 or crop_bottom <= crop_top or crop_bottom > primary.shape[0]:
        raise ValueError("Invalid crop bounds")

    number_of_fovs = len(mapped_fovs)
    base_rates = np.full((number_of_fovs, primary.shape[0]), np.nan, dtype=float)
    coverage = np.zeros(primary.shape[0], dtype=int)
    primary_rows = np.sum(np.clip(primary, 0.0, None), axis=1)
    upper_log_bounds = np.empty(number_of_fovs, dtype=float)
    lower_log_bounds = np.full(number_of_fovs, -8.0, dtype=float)

    for index, (mapped, target) in enumerate(zip(mapped_fovs, dtcf_values)):
        top = int(mapped["row_top"])
        bottom = int(mapped["row_bottom"])
        if top < crop_top or bottom > crop_bottom or bottom <= top:
            raise ValueError("A mapped FOV lies outside the crop")
        local_profile = np.clip(profile[top:bottom], 0.0, None)
        positive = local_profile[local_profile > 0.0]
        if positive.size == 0:
            raise ValueError(f"The wide-spectrum profile is empty in FOV {index + 1}")
        normalization = float(np.mean(positive))
        equivalent_rate = equivalent_rwo_from_dtcf(float(target), tau_us)
        if equivalent_rate <= 0.0:
            equivalent_rate = 1e-6
        base_rates[index, top:bottom] = equivalent_rate * local_profile / normalization
        coverage[top:bottom] += 1
        maximum_base_rate = float(np.nanmax(base_rates[index]))
        maximum_allowed_rate = (
            0.999 * planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS
        )
        upper_scale = maximum_allowed_rate / maximum_base_rate
        if upper_scale <= np.exp(lower_log_bounds[index]):
            raise ValueError(f"No usable rate range remains for FOV {index + 1}")
        upper_log_bounds[index] = float(np.log(upper_scale))

    if np.any(coverage[crop_top:crop_bottom] == 0):
        raise ValueError("At least one crop row is not covered by a FOV")

    targets = np.asarray(dtcf_values, dtype=float)

    def effective_by_fov(log_scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        factors = _row_factor_from_scales(
            log_scales, base_rates, coverage, tau_us
        )
        effective = []
        for mapped in mapped_fovs:
            top = int(mapped["row_top"])
            bottom = int(mapped["row_bottom"])
            weights = primary_rows[top:bottom]
            if float(np.sum(weights)) <= 0.0:
                weights = np.ones(bottom - top, dtype=float)
            effective.append(
                float(np.average(factors[top:bottom], weights=weights))
            )
        return np.asarray(effective, dtype=float), factors

    def residuals(log_scales: np.ndarray) -> np.ndarray:
        effective, _factors = effective_by_fov(log_scales)
        return (effective - targets) / targets

    initial = np.minimum(np.zeros(number_of_fovs), upper_log_bounds - 1e-8)
    fit = least_squares(
        residuals,
        initial,
        bounds=(lower_log_bounds, upper_log_bounds),
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
        max_nfev=400,
    )
    effective, factors = effective_by_fov(fit.x)
    step_factors, _step_coverage = fov_mapping.build_dtcf_row_map(
        mapped_fovs,
        dtcf_values,
        primary.shape[0],
        crop_top,
        crop_bottom,
    )
    return {
        "line_factors": factors,
        "fov_step_factors": step_factors,
        "coverage_count": coverage,
        "regional_scale_factors": np.exp(fit.x),
        "target_dtcf": targets,
        "effective_line_dtcf_by_fov": effective,
        "relative_residual_percent_by_fov": 100.0 * (effective / targets - 1.0),
        "optimizer_success": bool(fit.success),
        "optimizer_message": str(fit.message),
        "optimizer_cost": float(fit.cost),
    }


def simple_linewise_validation_rows(
    timepoints: Sequence[Mapping[str, Any]],
    *,
    baseline_quantile: float = 0.25,
    hotspot_quantile: float = 0.90,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize regional means, low-signal outer lines, and central hotspots.

    ``baseline`` is defined operationally as the lowest quartile of the
    smoothed wide-spectrum profile in FOV 1 or FOV 3.  ``hotspot`` is the
    highest decile in FOV 2.  These definitions are deliberately simple and
    are recorded in the output instead of being presented as anatomical ROIs.
    """
    if not 0.0 < baseline_quantile < 1.0:
        raise ValueError("baseline_quantile must lie between 0 and 1")
    if not 0.0 < hotspot_quantile < 1.0:
        raise ValueError("hotspot_quantile must lie between 0 and 1")
    fov_rows: list[dict[str, Any]] = []
    hotspot_rows: list[dict[str, Any]] = []
    for timepoint in timepoints:
        factors = np.asarray(timepoint["line_factors"], dtype=float)
        wide = np.asarray(timepoint["wide_profile"], dtype=float)
        primary_rows = np.sum(
            np.clip(np.asarray(timepoint["planar_image"], dtype=float), 0.0, None),
            axis=1,
        )
        by_scan: dict[int, dict[str, Any]] = {}
        for index, (mapped, target) in enumerate(
            zip(timepoint["mapped_fovs"], timepoint["dtcf_values"]), start=1
        ):
            top = int(mapped["row_top"])
            bottom = int(mapped["row_bottom"])
            local_factors = factors[top:bottom]
            local_wide = wide[top:bottom]
            local_weights = primary_rows[top:bottom]
            if float(np.sum(local_weights)) <= 0.0:
                local_weights = np.ones(bottom - top, dtype=float)
            low_threshold = float(np.quantile(local_wide, baseline_quantile))
            hotspot_threshold = float(np.quantile(local_wide, hotspot_quantile))
            low_mask = local_wide <= low_threshold
            high_mask = local_wide >= hotspot_threshold
            row = {
                "timepoint": str(timepoint["label"]),
                "study_date": str(timepoint["study_date"]),
                "scan_index": index,
                "target_dtcf": float(target),
                "arithmetic_mean_line_dtcf": float(np.mean(local_factors)),
                "primary_count_weighted_mean_line_dtcf": float(
                    np.average(local_factors, weights=local_weights)
                ),
                "weighted_minus_target": float(
                    np.average(local_factors, weights=local_weights)
                    - float(target)
                ),
                "baseline_quantile": baseline_quantile,
                "baseline_line_count": int(np.sum(low_mask)),
                "baseline_mean_line_dtcf": float(np.mean(local_factors[low_mask])),
                "hotspot_quantile": hotspot_quantile,
                "hotspot_line_count": int(np.sum(high_mask)),
                "hotspot_mean_line_dtcf": float(np.mean(local_factors[high_mask])),
                "hotspot_maximum_line_dtcf": float(np.max(local_factors[high_mask])),
            }
            fov_rows.append(row)
            by_scan[index] = row
        if {1, 2, 3}.issubset(by_scan):
            hotspot_rows.append(
                {
                    "timepoint": str(timepoint["label"]),
                    "study_date": str(timepoint["study_date"]),
                    "superior_fov_target_dtcf": by_scan[1]["target_dtcf"],
                    "superior_baseline_dtcf": by_scan[1][
                        "baseline_mean_line_dtcf"
                    ],
                    "central_fov_target_dtcf": by_scan[2]["target_dtcf"],
                    "central_hotspot_mean_dtcf": by_scan[2][
                        "hotspot_mean_line_dtcf"
                    ],
                    "central_hotspot_maximum_dtcf": by_scan[2][
                        "hotspot_maximum_line_dtcf"
                    ],
                    "inferior_fov_target_dtcf": by_scan[3]["target_dtcf"],
                    "inferior_baseline_dtcf": by_scan[3][
                        "baseline_mean_line_dtcf"
                    ],
                }
            )
    return fov_rows, hotspot_rows


def _scan_date(scan: Mapping[str, Any]) -> str | None:
    date_time = dicom_loader.scan_datetime(dict(scan))
    return None if date_time is None else date_time.strftime("%Y%m%d")


def analyze_cycle(
    planar_dir: Path,
    qspect_dir: Path,
    patient_id: str,
    cycle_id: str,
    *,
    metadata_path: Path | None = fov_mapping.DEFAULT_DTCF_METADATA_PATH,
    smoothing_sigma_rows: float = 3.0,
) -> dict[str, Any]:
    """Run the exploratory line-DTCF analysis for one patient cycle."""
    fov_result = fov_mapping.analyze_cycle(
        planar_dir,
        qspect_dir,
        patient_id,
        cycle_id,
        metadata_path=metadata_path,
    )
    scans = ac.sorted_planar_scans(Path(planar_dir))
    scans_by_date: dict[str, list[Mapping[str, Any]]] = {}
    for scan in scans:
        date = _scan_date(scan)
        if date is not None:
            scans_by_date.setdefault(date, []).append(scan)

    timepoints: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    fov_qc_rows: list[dict[str, Any]] = []
    row_rows: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = list(fov_result["qc_table"])

    for timepoint in fov_result["timepoints"]:
        date = str(timepoint["study_date"])
        candidates = scans_by_date.get(date, [])
        if len(candidates) != 1:
            qc_rows.append(
                {
                    "patient_id": patient_id,
                    "cycle_id": cycle_id,
                    "timepoint": timepoint["label"],
                    "study_date": date,
                    "status": "missing_or_ambiguous_planar_scan",
                    "detail": f"{len(candidates)} full-body planar candidate(s)",
                }
            )
            continue
        scan = candidates[0]
        images = scan["images"]
        wide_profile = wide_spectrum_row_profile(
            images, smoothing_sigma_rows=smoothing_sigma_rows
        )
        fit = fit_linewise_dtcf_profile(
            wide_profile,
            timepoint["planar_image"],
            timepoint["mapped_fovs"],
            timepoint["dtcf_values"],
            int(timepoint["crop_top"]),
            int(timepoint["crop_bottom"]),
        )
        duration = planar_processing.acquisition_duration_seconds(images)
        global_rate, _counts, _rates = planar_processing.average_wide_spectrum_rate(
            images, duration
        )
        global_dtcf = dead_time.dead_time_correction_factor(
            global_rate,
            planar_processing.DEAD_TIME_TAU_US,
            max_calibrated_rwo_cps=(
                planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS
            ),
        )[0]
        crop_top = int(timepoint["crop_top"])
        crop_bottom = int(timepoint["crop_bottom"])
        line_metrics = fov_mapping.count_correction_metrics(
            timepoint["planar_image"],
            fit["line_factors"],
            crop_top,
            crop_bottom,
        )
        fov_metrics = fov_mapping.count_correction_metrics(
            timepoint["planar_image"],
            fit["fov_step_factors"],
            crop_top,
            crop_bottom,
        )
        global_increase = 100.0 * (global_dtcf - 1.0)
        result_row = {
            **timepoint,
            **fit,
            "wide_profile": wide_profile,
            "global_dtcf": global_dtcf,
            "global_count_increase_percent": global_increase,
            "fov_effective_dtcf": fov_metrics["effective_count_dtcf"],
            "fov_count_increase_percent": fov_metrics["count_increase_percent"],
            "line_effective_dtcf": line_metrics["effective_count_dtcf"],
            "line_count_increase_percent": line_metrics["count_increase_percent"],
        }
        timepoints.append(result_row)
        summary_rows.append(
            {
                "patient_id": patient_id,
                "cycle_id": cycle_id,
                "timepoint": timepoint["label"],
                "study_date": date,
                "global_dtcf": global_dtcf,
                "global_count_increase_percent": global_increase,
                "fov_effective_dtcf": fov_metrics["effective_count_dtcf"],
                "fov_count_increase_percent": fov_metrics["count_increase_percent"],
                "line_effective_dtcf": line_metrics["effective_count_dtcf"],
                "line_count_increase_percent": line_metrics["count_increase_percent"],
                "line_minus_fov_count_increase_point": (
                    line_metrics["count_increase_percent"]
                    - fov_metrics["count_increase_percent"]
                ),
                "optimizer_success": fit["optimizer_success"],
                "optimizer_cost": fit["optimizer_cost"],
            }
        )
        for index, mapped in enumerate(timepoint["mapped_fovs"]):
            fov_qc_rows.append(
                {
                    "patient_id": patient_id,
                    "cycle_id": cycle_id,
                    "timepoint": timepoint["label"],
                    "study_date": date,
                    "scan_index": index + 1,
                    "row_top": int(mapped["row_top"]),
                    "row_bottom": int(mapped["row_bottom"]),
                    "target_dtcf": fit["target_dtcf"][index],
                    "effective_line_dtcf": fit["effective_line_dtcf_by_fov"][index],
                    "relative_residual_percent": fit[
                        "relative_residual_percent_by_fov"
                    ][index],
                    "regional_scale_factor": fit["regional_scale_factors"][index],
                }
            )
        wide_normalized = wide_profile / np.nanmean(
            wide_profile[crop_top:crop_bottom]
        )
        primary_rows = np.sum(timepoint["planar_image"], axis=1)
        for row_index in range(crop_top, crop_bottom):
            row_rows.append(
                {
                    "patient_id": patient_id,
                    "cycle_id": cycle_id,
                    "timepoint": timepoint["label"],
                    "study_date": date,
                    "planar_row": row_index,
                    "wide_profile_relative": wide_normalized[row_index],
                    "primary_counts": primary_rows[row_index],
                    "coverage_count": fit["coverage_count"][row_index],
                    "fov_step_dtcf": fit["fov_step_factors"][row_index],
                    "line_dtcf": fit["line_factors"][row_index],
                }
            )

    validation_fov_rows, hotspot_rows = simple_linewise_validation_rows(
        timepoints
    )
    return {
        "patient_id": patient_id,
        "cycle_id": cycle_id,
        "timepoints": timepoints,
        "summary_rows": summary_rows,
        "fov_qc_rows": fov_qc_rows,
        "row_rows": row_rows,
        "qc_rows": qc_rows,
        "smoothing_sigma_rows": smoothing_sigma_rows,
        "validation_fov_rows": validation_fov_rows,
        "hotspot_rows": hotspot_rows,
    }


def plot_profiles(
    result: Mapping[str, Any], output_path: Path = PROFILE_FIGURE
) -> Path:
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No complete timepoint is available")
    figure, axes = plt.subplots(
        len(rows), 1, figsize=(12.5, max(4.2, 3.4 * len(rows))), squeeze=False
    )
    for axis, row in zip(axes.ravel(), rows):
        top = int(row["crop_top"])
        bottom = int(row["crop_bottom"])
        indices = np.arange(top, bottom)
        axis.step(
            indices,
            np.asarray(row["fov_step_factors"])[top:bottom],
            where="mid",
            color="#555555",
            linestyle="--",
            linewidth=2.0,
            label="DTCF par FOV",
        )
        axis.plot(
            indices,
            np.asarray(row["line_factors"])[top:bottom],
            color="#0072B2",
            linewidth=2.4,
            label="DTCF estimé par ligne",
        )
        axis.set_ylabel(f"{row['label']}\nDTCF", fontsize=14)
        axis.tick_params(labelsize=12)
        axis.grid(axis="y", linestyle="--", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=12, ncol=2)
    axes[-1, 0].set_xlabel("Ligne de l’image planaire", fontsize=15)
    figure.suptitle(
        "Le profil par ligne conserve les DTCF régionaux tout en suivant les comptes",
        fontsize=21,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def plot_count_effect(
    result: Mapping[str, Any], output_path: Path = COUNT_FIGURE
) -> Path:
    rows = list(result["summary_rows"])
    if not rows:
        raise ValueError("No complete timepoint is available")
    x = np.arange(len(rows), dtype=float)
    width = 0.24
    figure, axis = plt.subplots(figsize=(max(9.0, 1.7 * len(rows)), 6.3))
    scenarios = (
        ("Globale", "global_count_increase_percent", "#999999"),
        ("Par FOV", "fov_count_increase_percent", "#E69F00"),
        ("Par ligne", "line_count_increase_percent", "#0072B2"),
    )
    for offset, (label, field, color) in enumerate(scenarios):
        values = np.asarray([float(row[field]) for row in rows])
        bars = axis.bar(
            x + (offset - 1) * width,
            values,
            width=width,
            color=color,
            edgecolor="#333333",
            linewidth=0.7,
            label=label,
        )
        axis.bar_label(
            bars,
            labels=[f"{value:.2f}" for value in values],
            padding=2,
            fontsize=11,
        )
    axis.set_xticks(x, [str(row["timepoint"]) for row in rows], fontsize=13)
    axis.tick_params(axis="y", labelsize=13)
    axis.set_ylabel("Augmentation des comptes primaires du crop (%)", fontsize=15)
    axis.set_title(
        "La méthode par ligne redistribue la correction FOV sans modifier substantiellement son effet total",
        fontsize=20,
        fontweight="bold",
    )
    axis.grid(axis="y", linestyle="--", alpha=0.25)
    axis.legend(frameon=False, fontsize=12, ncol=3)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def plot_fov_mean_validation(
    result: Mapping[str, Any],
    output_path: Path = SIMPLE_FOV_VALIDATION_FIGURE,
) -> Path:
    rows = list(result["validation_fov_rows"])
    timepoints = [str(row["label"]) for row in result["timepoints"]]
    if not rows or not timepoints:
        raise ValueError("No simple line-DTCF validation is available")
    ncols = 2
    nrows = int(np.ceil(len(timepoints) / ncols))
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(13.0, max(5.4, 4.7 * nrows)),
        squeeze=False,
    )
    for axis, label in zip(axes.ravel(), timepoints):
        local = sorted(
            [row for row in rows if row["timepoint"] == label],
            key=lambda row: int(row["scan_index"]),
        )
        x = np.arange(3, dtype=float)
        width = 0.24
        scenarios = (
            ("DTCF Siemens", "target_dtcf", "#777777"),
            ("Moyenne simple", "arithmetic_mean_line_dtcf", "#56B4E9"),
            (
                "Moyenne pondérée",
                "primary_count_weighted_mean_line_dtcf",
                "#E69F00",
            ),
        )
        for offset, (scenario, field, color) in enumerate(scenarios):
            values = np.asarray([float(row[field]) for row in local])
            axis.bar(
                x + (offset - 1) * width,
                values - 1.0,
                bottom=1.0,
                width=width,
                color=color,
                edgecolor="#333333",
                linewidth=0.7,
                label=scenario,
            )
        axis.set_xticks(x, ["Supérieur", "Central", "Inférieur"], fontsize=12)
        axis.tick_params(axis="y", labelsize=12)
        axis.set_ylabel("DTCF", fontsize=14)
        axis.set_title(label, fontsize=17, fontweight="bold")
        axis.grid(axis="y", linestyle="--", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.ravel()[len(timepoints) :]:
        axis.axis("off")
    axes[0, 0].legend(frameon=False, fontsize=10, ncol=3, loc="upper center")
    figure.suptitle(
        "La moyenne pondérée par les comptes reproduit les DTCF des FOV",
        fontsize=21,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def plot_baseline_and_hotspots(
    result: Mapping[str, Any],
    output_path: Path = SIMPLE_HOTSPOT_FIGURE,
) -> Path:
    rows = list(result["hotspot_rows"])
    if not rows:
        raise ValueError("No baseline or hotspot summary is available")
    x = np.arange(len(rows), dtype=float)
    labels = [str(row["timepoint"]) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))

    axes[0].plot(
        x,
        [float(row["superior_fov_target_dtcf"]) for row in rows],
        color="#0072B2",
        marker="o",
        linestyle="--",
        linewidth=2.0,
        label="FOV supérieur — cible",
    )
    axes[0].plot(
        x,
        [float(row["superior_baseline_dtcf"]) for row in rows],
        color="#0072B2",
        marker="o",
        linewidth=2.4,
        label="FOV supérieur — faibles intensités",
    )
    axes[0].plot(
        x,
        [float(row["inferior_fov_target_dtcf"]) for row in rows],
        color="#009E73",
        marker="s",
        linestyle="--",
        linewidth=2.0,
        label="FOV inférieur — cible",
    )
    axes[0].plot(
        x,
        [float(row["inferior_baseline_dtcf"]) for row in rows],
        color="#009E73",
        marker="s",
        linewidth=2.4,
        label="FOV inférieur — faibles intensités",
    )
    axes[0].set_title(
        "Lignes de faible intensité des FOV externes",
        fontsize=17,
        fontweight="bold",
    )

    axes[1].plot(
        x,
        [float(row["central_fov_target_dtcf"]) for row in rows],
        color="#555555",
        marker="o",
        linestyle="--",
        linewidth=2.0,
        label="FOV central — cible",
    )
    axes[1].plot(
        x,
        [float(row["central_hotspot_mean_dtcf"]) for row in rows],
        color="#D55E00",
        marker="o",
        linewidth=2.4,
        label="Hotspots — moyenne",
    )
    axes[1].plot(
        x,
        [float(row["central_hotspot_maximum_dtcf"]) for row in rows],
        color="#A33A00",
        marker="^",
        linewidth=2.0,
        label="Hotspots — maximum",
    )
    axes[1].set_title(
        "10 % des lignes les plus intenses du FOV central",
        fontsize=17,
        fontweight="bold",
    )

    for axis in axes:
        axis.set_xticks(x, labels, fontsize=12)
        axis.tick_params(axis="y", labelsize=12)
        axis.set_ylabel("DTCF", fontsize=14)
        axis.grid(axis="y", linestyle="--", alpha=0.25)
        axis.legend(frameon=False, fontsize=10)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        "Les faibles intensités restent sous les cibles; les hotspots centraux les dépassent",
        fontsize=20,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def write_report(result: Mapping[str, Any], output_path: Path = REPORT_PATH) -> Path:
    maximum_residual = max(
        (
            abs(float(row["relative_residual_percent"]))
            for row in result["fov_qc_rows"]
        ),
        default=float("nan"),
    )
    lines = [
        "Estimation exploratoire du DTCF ligne par ligne",
        "=" * 51,
        "",
        "Méthode",
        "-------",
        "1. Somme des quatre fenêtres brutes séparément pour AP et PA.",
        "2. Moyenne arithmétique AP/PA, puis somme horizontale pour obtenir un profil par ligne.",
        f"3. Lissage gaussien du profil (sigma = {result['smoothing_sigma_rows']:.1f} lignes).",
        "4. Conversion du profil relatif en taux équivalents avec la fonction globale paralysable.",
        "5. Ajustement de trois échelles régionales afin que la moyenne pondérée par les comptes primaires reproduise les DTCF Siemens des trois FOV.",
        "6. Dans les chevauchements, moyenne des estimations provenant des FOV couvrants.",
        "",
        "Interprétation",
        "--------------",
        "La méthode redistribue longitudinalement la correction disponible par FOV.",
        "Elle ne constitue pas une calibration indépendante par ligne et ne prouve pas la précision locale.",
        "La validation régionale compare la cible à la moyenne simple et à la moyenne pondérée par les comptes primaires.",
        "Les lignes de base sont définies comme le quartile de plus faible intensité des FOV supérieur et inférieur.",
        "Les hotspots centraux sont définis comme le décile de plus forte intensité du FOV central.",
        "La moyenne pondérée reproduit la cible par construction; ce contrôle vérifie l'implémentation, pas l'exactitude physique locale.",
        "Une validation expérimentale avec taux de comptage connu pendant un balayage demeure nécessaire.",
        f"Résidu régional absolu maximal après ajustement : {maximum_residual:.4f} %.",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def save_outputs(result: Mapping[str, Any], output_dir: Path = OUTPUT_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _write_csv(output_dir / SUMMARY_CSV.name, result["summary_rows"]),
        _write_csv(output_dir / FOV_QC_CSV.name, result["fov_qc_rows"]),
        _write_csv(output_dir / ROW_PROFILE_CSV.name, result["row_rows"]),
        _write_csv(output_dir / TIMEPOINT_QC_CSV.name, result["qc_rows"]),
        _write_csv(
            output_dir / SIMPLE_FOV_VALIDATION_CSV.name,
            result["validation_fov_rows"],
        ),
        _write_csv(
            output_dir / SIMPLE_HOTSPOT_CSV.name,
            result["hotspot_rows"],
        ),
        plot_profiles(result, output_dir / PROFILE_FIGURE.name),
        plot_count_effect(result, output_dir / COUNT_FIGURE.name),
        plot_fov_mean_validation(
            result, output_dir / SIMPLE_FOV_VALIDATION_FIGURE.name
        ),
        plot_baseline_and_hotspots(
            result, output_dir / SIMPLE_HOTSPOT_FIGURE.name
        ),
        write_report(result, output_dir / REPORT_PATH.name),
    ]
    return paths


def run_cycle(
    planar_dir: Path,
    qspect_dir: Path,
    patient_id: str,
    cycle_id: str,
    *,
    metadata_path: Path | None = fov_mapping.DEFAULT_DTCF_METADATA_PATH,
    smoothing_sigma_rows: float = 3.0,
) -> dict[str, Any]:
    result = analyze_cycle(
        planar_dir,
        qspect_dir,
        patient_id,
        cycle_id,
        metadata_path=metadata_path,
        smoothing_sigma_rows=smoothing_sigma_rows,
    )
    output_dir = figure_layout.patient_cycle_dir(__file__, patient_id, cycle_id)
    paths = save_outputs(result, output_dir)
    print(f"DTCF line-by-line: {patient_id}/{cycle_id}")
    for path in paths:
        print(f"  {path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planar-dir", type=Path)
    parser.add_argument("--qspect-dir", type=Path)
    parser.add_argument("--patient", default=os.environ.get("FIG_PATIENT", "p11"))
    parser.add_argument(
        "--cycle", default=os.environ.get("FIG_CYCLE", "2026-05__Studies")
    )
    parser.add_argument(
        "--metadata", type=Path, default=fov_mapping.DEFAULT_DTCF_METADATA_PATH
    )
    parser.add_argument("--sigma-rows", type=float, default=3.0)
    args = parser.parse_args()
    planar_dir = args.planar_dir or planar_processing.default_planar_study_dir()
    qspect_dir = args.qspect_dir or qspect_processing.default_qspect_dir()
    run_cycle(
        planar_dir,
        qspect_dir,
        args.patient,
        args.cycle,
        metadata_path=args.metadata,
        smoothing_sigma_rows=args.sigma_rows,
    )


if __name__ == "__main__":
    main()
