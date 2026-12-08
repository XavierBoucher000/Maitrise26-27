"""Estimate hotspot DTCF profiles over the three mapped SPECT FOVs.

This deliberately simple model is separate from ``dtcf_line_by_line``.  It
does not evaluate the paralyzable dead-time equation and does not use a
continuous local-DTCF profile.  Instead it:

1. identifies the hottest active rows or pixels from the complete planar image;
2. constructs a binary and a continuous full-image hotness profile;
3. calibrates both profiles so that their primary-count-weighted means
   reproduce the Siemens DTCF separately in each of the three mapped FOVs;
4. leaves rows outside the union of the three FOVs uncorrected (NaN), because
   no Siemens DTCF target is available there.

The result is a two-component sensitivity analysis, not an independent local
dead-time calibration.  Its purpose is to test whether a simple background /
hotspot decomposition can redistribute the regional DTCFs before returning to
a physically calibrated line-by-line model.  The older central-FOV estimate is
retained only to define a conservative contrast amplitude.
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
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.ndimage import find_objects, gaussian_filter, gaussian_filter1d, label

from core import dicom_loader, figure_layout, planar_processing, qspect_processing
from crop_alignment import planar_fov_dtcf_map as fov_mapping
from corrections.ct_attenuation import attenuation_correction as ac


OUTPUT_DIR = figure_layout.patient_cycle_dir(__file__)
SUMMARY_CSV = OUTPUT_DIR / "dtcf_two_zone_summary.csv"
ROW_CSV = OUTPUT_DIR / "dtcf_two_zone_rows.csv"
QC_CSV = OUTPUT_DIR / "dtcf_two_zone_timepoint_qc.csv"
PROFILE_FIGURE = OUTPUT_DIR / "01_two_zone_central_profiles.png"
ESTIMATE_FIGURE = OUTPUT_DIR / "02_baseline_and_hotspot_dtcf.png"
VALIDATION_FIGURE = OUTPUT_DIR / "03_central_fov_balance_validation.png"
DISTRIBUTION_FIGURE = OUTPUT_DIR / "04_binary_vs_distributed_profiles.png"
PLANAR_HOT_REGION_FIGURE = OUTPUT_DIR / "05_hot_regions_on_planar.png"
PLANAR_HOT_ISODOSE_FIGURE = OUTPUT_DIR / "06_hot_zone_percentile_map.png"
BASELINE_SENSITIVITY_FIGURE = OUTPUT_DIR / "07_hotspot_dtcf_vs_non_hot_baseline.png"
OUTER_FLOOR_FIGURE = OUTPUT_DIR / "08_two_zone_profiles_outer_fov_floor.png"
JUNCTION_COMPARISON_DIR = "comparaison_jonction"
BASELINE_SENSITIVITY_CSV = OUTPUT_DIR / "dtcf_hotspot_baseline_sensitivity.csv"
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


def wide_spectrum_row_profile(
    images: Sequence[Mapping[str, Any]],
    *,
    smoothing_sigma_rows: float = 3.0,
) -> np.ndarray:
    """Return the smoothed raw AP/PA arithmetic-mean four-window profile."""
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


def wide_spectrum_planar_image(
    images: Sequence[Mapping[str, Any]],
    *,
    smoothing_sigma_pixels: float = 1.5,
    align_pa_to_ap: bool = planar_processing.ALIGN_PA_TO_AP,
) -> np.ndarray:
    """Return a smoothed AP/PA arithmetic-mean four-window planar image.

    This image is used only to localize high-count regions. It follows the
    wide-spectrum definition used for dead-time estimation; it is not a DTCF
    map. PA is horizontally flipped into AP patient orientation when
    ``align_pa_to_ap`` is enabled.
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
    pa_image = view_images["PA"]
    if align_pa_to_ap:
        pa_image = np.fliplr(pa_image)
    wide_image = 0.5 * (view_images["AP"] + pa_image)
    wide_image = np.clip(wide_image, 0.0, None)
    if smoothing_sigma_pixels > 0.0:
        wide_image = gaussian_filter(
            wide_image.astype(float),
            float(smoothing_sigma_pixels),
            mode="nearest",
        )
    if not np.all(np.isfinite(wide_image)) or float(np.sum(wide_image)) <= 0.0:
        raise ValueError("The wide-spectrum planar image is empty or invalid")
    return wide_image


def hot_zone_percentile_bands(
    image: np.ndarray,
    row_top: int,
    row_bottom: int,
    *,
    cumulative_percentages: Sequence[float] = (10.0, 15.0, 20.0, 25.0),
    support_threshold_fraction: float = 0.01,
) -> np.ndarray:
    """Classify nested high-count pixel fractions inside one row interval.

    Returned labels are 0 outside the selected hot fractions and 1..N from
    the outermost to the hottest band. With the default percentages, the
    hottest 10 % form the innermost band and successive 5 % bands extend the
    display to the hottest 25 %. Percentages refer to pixels in the activity
    support (at least 1 % of the local maximum), not to dose or injected
    activity.
    """
    array = np.nan_to_num(
        np.asarray(image, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
    )
    array = np.clip(array, 0.0, None)
    top = max(0, int(row_top))
    bottom = min(array.shape[0], int(row_bottom))
    percentages = np.asarray(cumulative_percentages, dtype=float)
    if top >= bottom:
        raise ValueError("The hot-zone row interval is empty")
    if (
        percentages.ndim != 1
        or percentages.size == 0
        or np.any(percentages <= 0.0)
        or np.any(percentages > 100.0)
        or np.any(np.diff(percentages) <= 0.0)
    ):
        raise ValueError("Hot-zone percentages must be strictly increasing in (0, 100]")
    crop = array[top:bottom]
    local_maximum = float(np.max(crop))
    if local_maximum <= 0.0:
        raise ValueError("The hot-zone image interval contains no positive counts")
    support = crop >= float(support_threshold_fraction) * local_maximum
    flat_support = np.flatnonzero(support.ravel())
    if flat_support.size == 0:
        raise ValueError("The hot-zone activity support is empty")
    support_values = crop.ravel()[flat_support]
    ranked = flat_support[np.argsort(support_values, kind="stable")[::-1]]
    labels_crop = np.zeros(crop.size, dtype=np.uint8)
    previous = 0
    band_count = percentages.size
    for index, percentage in enumerate(percentages):
        stop = min(
            ranked.size,
            max(previous + 1, int(np.ceil(percentage / 100.0 * ranked.size))),
        )
        labels_crop[ranked[previous:stop]] = band_count - index
        previous = stop
    labels = np.zeros(array.shape, dtype=np.uint8)
    labels[top:bottom] = labels_crop.reshape(crop.shape)
    return labels


def estimate_two_zone_dtcf(
    wide_profile: np.ndarray,
    primary_image: np.ndarray,
    mapped_fovs: Sequence[Mapping[str, Any]],
    dtcf_values: Sequence[float],
    *,
    hotspot_quantile: float = 0.90,
    soft_lower_quantile: float = 0.25,
    soft_upper_quantile: float = 0.90,
) -> dict[str, Any]:
    """Solve one central-hotspot DTCF from a two-zone count balance.

    The baseline DTCF is the primary-count-weighted mean of the superior and
    inferior Siemens DTCFs.  Within the central FOV, rows above the requested
    wide-spectrum quantile form the hotspot.  The hotspot DTCF is then solved
    analytically from the central-FOV primary-count balance.
    """
    profile = np.asarray(wide_profile, dtype=float)
    primary = np.asarray(primary_image, dtype=float)
    if primary.ndim != 2 or profile.shape != (primary.shape[0],):
        raise ValueError("wide_profile must contain one value per primary-image row")
    if len(mapped_fovs) != 3 or len(dtcf_values) != 3:
        raise ValueError("The two-zone model requires exactly three FOVs and DTCFs")
    if not 0.0 < hotspot_quantile < 1.0:
        raise ValueError("hotspot_quantile must lie between 0 and 1")
    if not 0.0 <= soft_lower_quantile < soft_upper_quantile <= 1.0:
        raise ValueError("soft quantiles must satisfy 0 <= lower < upper <= 1")

    ordered = sorted(
        zip(mapped_fovs, dtcf_values),
        key=lambda item: int(item[0]["fov"].scan_index),
    )
    primary_rows = np.sum(np.clip(primary, 0.0, None), axis=1)

    def bounds(mapped: Mapping[str, Any]) -> tuple[int, int]:
        top = int(mapped["row_top"])
        bottom = int(mapped["row_bottom"])
        if top < 0 or bottom > primary.shape[0] or bottom <= top:
            raise ValueError("A mapped FOV has invalid planar-row bounds")
        return top, bottom

    outer_counts: list[float] = []
    outer_targets: list[float] = []
    for mapped, target in (ordered[0], ordered[2]):
        top, bottom = bounds(mapped)
        counts = float(np.sum(primary_rows[top:bottom]))
        if counts <= 0.0:
            raise ValueError("An external FOV contains no positive primary counts")
        outer_counts.append(counts)
        outer_targets.append(float(target))
    baseline_dtcf = float(np.average(outer_targets, weights=outer_counts))

    central_mapped, central_target_raw = ordered[1]
    central_top, central_bottom = bounds(central_mapped)
    central_profile = profile[central_top:central_bottom]
    central_counts = primary_rows[central_top:central_bottom]
    # Select an exact number of rows.  A direct ``>= quantile`` comparison can
    # incorrectly classify every row as a hotspot when many profile values are
    # tied at the quantile threshold.
    hotspot_line_count = max(
        1,
        int(np.ceil((1.0 - hotspot_quantile) * central_profile.size)),
    )
    hotspot_indices = np.argsort(central_profile, kind="stable")[-hotspot_line_count:]
    hotspot_mask = np.zeros(central_profile.size, dtype=bool)
    hotspot_mask[hotspot_indices] = True
    threshold = float(np.min(central_profile[hotspot_mask]))
    baseline_mask = ~hotspot_mask
    hotspot_counts = float(np.sum(central_counts[hotspot_mask]))
    baseline_counts = float(np.sum(central_counts[baseline_mask]))
    total_counts = hotspot_counts + baseline_counts
    if hotspot_counts <= 0.0 or total_counts <= 0.0:
        raise ValueError("The central hotspot contains no positive primary counts")

    central_target = float(central_target_raw)
    hotspot_dtcf = float(
        (central_target * total_counts - baseline_dtcf * baseline_counts)
        / hotspot_counts
    )
    reconstructed = float(
        (baseline_dtcf * baseline_counts + hotspot_dtcf * hotspot_counts)
        / total_counts
    )
    if not np.isfinite(hotspot_dtcf):
        raise ValueError("The solved hotspot DTCF is not finite")

    central_factors = np.full(central_bottom - central_top, baseline_dtcf)
    central_factors[hotspot_mask] = hotspot_dtcf

    # A less abrupt alternative: transform the smoothed wide-spectrum profile
    # into a continuous hotness weight.  The lower quartile is assigned weight
    # zero, the upper reference quantile weight one, and intermediate lines are
    # linearly interpolated.  Only one amplitude is solved; no paralyzable
    # dead-time model or linewise-DTCF fit is involved.
    soft_low = float(np.quantile(central_profile, soft_lower_quantile))
    soft_high = float(np.quantile(central_profile, soft_upper_quantile))
    if soft_high <= soft_low:
        raise ValueError("The central profile has no usable soft-weight range")
    soft_weights = np.clip(
        (central_profile - soft_low) / (soft_high - soft_low),
        0.0,
        1.0,
    )
    weighted_hotness = float(
        np.sum(central_counts * soft_weights) / total_counts
    )
    if weighted_hotness <= 0.0:
        raise ValueError("The distributed hotness weight is zero")
    soft_amplitude = float(
        (central_target - baseline_dtcf) / weighted_hotness
    )
    soft_factors = baseline_dtcf + soft_amplitude * soft_weights
    soft_reconstructed = float(
        np.sum(central_counts * soft_factors) / total_counts
    )
    row_indices = np.arange(central_top, central_bottom, dtype=int)
    return {
        "superior_target_dtcf": float(ordered[0][1]),
        "central_target_dtcf": central_target,
        "inferior_target_dtcf": float(ordered[2][1]),
        "superior_primary_counts": outer_counts[0],
        "inferior_primary_counts": outer_counts[1],
        "baseline_dtcf": baseline_dtcf,
        "hotspot_dtcf": hotspot_dtcf,
        "hotspot_quantile": float(hotspot_quantile),
        "hotspot_threshold": threshold,
        "hotspot_line_count": int(hotspot_line_count),
        "central_line_count": int(hotspot_mask.size),
        "hotspot_primary_counts": hotspot_counts,
        "baseline_primary_counts": baseline_counts,
        "hotspot_primary_count_fraction": hotspot_counts / total_counts,
        "reconstructed_central_dtcf": reconstructed,
        "reconstruction_residual": reconstructed - central_target,
        "physical_solution": bool(hotspot_dtcf >= 1.0),
        "central_top": central_top,
        "central_bottom": central_bottom,
        "central_row_indices": row_indices,
        "central_profile": central_profile,
        "central_primary_counts": central_counts,
        "central_hotspot_mask": hotspot_mask,
        "central_factors": central_factors,
        "soft_lower_quantile": float(soft_lower_quantile),
        "soft_upper_quantile": float(soft_upper_quantile),
        "soft_profile_low": soft_low,
        "soft_profile_high": soft_high,
        "soft_weights": soft_weights,
        "soft_effective_hotness": weighted_hotness,
        "soft_amplitude": soft_amplitude,
        "soft_factors": soft_factors,
        "soft_minimum_dtcf": float(np.min(soft_factors)),
        "soft_maximum_dtcf": float(np.max(soft_factors)),
        "soft_reconstructed_central_dtcf": soft_reconstructed,
        "soft_reconstruction_residual": soft_reconstructed - central_target,
        "soft_physical_solution": bool(np.min(soft_factors) >= 1.0),
    }


def _calibrate_centered_profile_to_fovs(
    score: np.ndarray,
    primary_rows: np.ndarray,
    mapped_fovs: Sequence[Mapping[str, Any]],
    dtcf_values: Sequence[float],
    amplitude: float,
    *,
    overlap_owner: np.ndarray | None = None,
) -> dict[str, Any]:
    """Center one full-image score so every FOV mean reproduces its target.

    A local offset is solved for every FOV. In overlap rows, offsets are
    averaged unless one covering FOV is explicitly assigned. The amplitude is
    reduced only when needed to keep every calibrated factor at least one.
    """
    score = np.asarray(score, dtype=float)
    counts = np.asarray(primary_rows, dtype=float)
    targets = np.asarray(dtcf_values, dtype=float)
    nrows = score.size
    nfovs = len(mapped_fovs)
    if counts.shape != (nrows,):
        raise ValueError("primary_rows must have one value per score row")
    if targets.shape != (nfovs,) or nfovs == 0:
        raise ValueError("One DTCF target is required for every FOV")

    membership = np.zeros((nrows, nfovs), dtype=float)
    bounds: list[tuple[int, int]] = []
    for index, mapped in enumerate(mapped_fovs):
        top = int(mapped["row_top"])
        bottom = int(mapped["row_bottom"])
        if top < 0 or bottom > nrows or bottom <= top:
            raise ValueError("A mapped FOV has invalid planar-row bounds")
        membership[top:bottom, index] = 1.0
        bounds.append((top, bottom))
    coverage = np.sum(membership, axis=1)
    covered = coverage > 0.0
    design = np.zeros_like(membership)
    design[covered] = membership[covered] / coverage[covered, None]
    if overlap_owner is not None:
        owners = np.asarray(overlap_owner, dtype=int)
        if owners.shape != (nrows,) or np.any((owners < -1) | (owners >= nfovs)):
            raise ValueError("Invalid overlap owner indices")
        assigned = np.flatnonzero(owners >= 0)
        if np.any(coverage[assigned] < 2) or np.any(
            membership[assigned, owners[assigned]] == 0.0
        ):
            raise ValueError("An overlap owner must cover the assigned row")
        design[assigned] = 0.0
        design[assigned, owners[assigned]] = 1.0

    # A mean of exactly 1 together with DTCF >= 1 leaves no room for
    # positive correction in that FOV. Give those bounds precedence over
    # overlap heuristics; otherwise a 50/50 blend can require factors < 1.
    unity = np.any(membership[:, targets == 1.0] > 0.0, axis=1)
    if np.any(unity):
        design[unity] = 0.0
        score = np.where(unity, 0.0, score)

    matrix = np.zeros((nfovs, nfovs), dtype=float)
    score_means = np.zeros(nfovs, dtype=float)
    for row_index, (top, bottom) in enumerate(bounds):
        weights = np.clip(counts[top:bottom], 0.0, None)
        if float(np.sum(weights)) <= 0.0:
            weights = np.ones(bottom - top, dtype=float)
        matrix[row_index] = np.average(
            design[top:bottom], axis=0, weights=weights
        )
        score_means[row_index] = float(
            np.average(score[top:bottom], weights=weights)
        )

    def solve(requested_amplitude: float) -> tuple[np.ndarray, np.ndarray]:
        rhs = targets - 1.0 - float(requested_amplitude) * score_means
        offsets = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        factors = np.full(nrows, np.nan, dtype=float)
        factors[covered] = (
            1.0 + float(requested_amplitude) * score[covered]
            + design[covered] @ offsets
        )
        return factors, offsets

    requested_amplitude = max(0.0, float(amplitude))
    base_factors, _base_offsets = solve(0.0)
    proposed_factors, _proposed_offsets = solve(requested_amplitude)
    applied_scale = 1.0
    if requested_amplitude > 0.0 and np.nanmin(proposed_factors) < 1.0:
        delta = proposed_factors - base_factors
        declining = covered & (delta < 0.0)
        if np.any(declining):
            limit = np.min((base_factors[declining] - 1.0) / -delta[declining])
            applied_scale = float(np.clip(0.999 * limit, 0.0, 1.0))
    applied_amplitude = requested_amplitude * applied_scale
    factors, offsets = solve(applied_amplitude)

    weighted_means = []
    for top, bottom in bounds:
        weights = np.clip(counts[top:bottom], 0.0, None)
        if float(np.sum(weights)) <= 0.0:
            weights = np.ones(bottom - top, dtype=float)
        weighted_means.append(
            float(np.average(factors[top:bottom], weights=weights))
        )
    return {
        "factors": factors,
        "coverage": coverage.astype(int),
        "offsets": 1.0 + offsets,
        "requested_amplitude": requested_amplitude,
        "applied_amplitude": applied_amplitude,
        "amplitude_scale": applied_scale,
        "weighted_means": np.asarray(weighted_means, dtype=float),
        "target_dtcf": targets,
        "residuals": np.asarray(weighted_means, dtype=float) - targets,
        "physical_solution": bool(np.nanmin(factors) >= 1.0 - 1e-10),
    }


def _closest_covering_fov(
    bounds: Sequence[tuple[int, int]], covering: Sequence[int], peak: int,
) -> int:
    def distance(i: int) -> tuple[float, float, int]:
        top, bottom = bounds[i]
        return (
            max(top - peak, peak - (bottom - 1), 0),
            abs(peak - (top + bottom - 1) / 2),
            i,
        )

    return min(covering, key=distance)


def _peak_overlap_owners(
    profile: np.ndarray,
    hotspot_mask: np.ndarray,
    mapped_fovs: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Assign hot overlap rows to the covering FOV closest to their band's peak."""
    owners = np.full(len(profile), -1, dtype=int)
    bounds = [(int(fov["row_top"]), int(fov["row_bottom"])) for fov in mapped_fovs]
    hot = np.flatnonzero(hotspot_mask)
    for band in np.split(hot, np.flatnonzero(np.diff(hot) > 1) + 1):
        if not band.size:
            continue
        peak = int(band[np.argmax(profile[band])])
        for row in band:
            covering = [i for i, (top, bottom) in enumerate(bounds) if top <= row < bottom]
            if len(covering) < 2:
                continue

            owners[row] = _closest_covering_fov(bounds, covering, peak)
    return owners


def _pixel_overlap_owners(
    wide: np.ndarray, hot: np.ndarray, mapped_fovs: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Assign each 8-connected hot region using its own 2D intensity peak."""
    owners = np.full(wide.shape, -1, dtype=int)
    bounds = [(int(fov["row_top"]), int(fov["row_bottom"])) for fov in mapped_fovs]
    covering = [
        [i for i, (top, bottom) in enumerate(bounds) if top <= row < bottom]
        for row in range(wide.shape[0])
    ]
    labels, _ = label(hot, structure=np.ones((3, 3), dtype=bool))
    for index, region in enumerate(find_objects(labels), start=1):
        if region is None:
            continue
        top = region[0].start
        component = labels[region] == index
        rr, cc = np.nonzero(component)
        peak = top + int(rr[np.argmax(wide[region][rr, cc])])
        for local_row in np.unique(rr):
            options = covering[top + local_row]
            if len(options) > 1:
                owners[region][local_row, component[local_row]] = _closest_covering_fov(
                    bounds, options, peak,
                )
    return owners


def fit_peak_junction(
    row: Mapping[str, Any],
    *,
    amplitude: float | None = None,
    cold_priority_scans: Sequence[int] = (),
) -> dict[str, Any]:
    """Recalibrate the same binary model with only hot overlap ownership changed."""
    hot = np.asarray(row["full_hotspot_mask"], dtype=bool)
    owners = (
        np.asarray(row["pixel_overlap_owner"], dtype=int).copy()
        if "pixel_overlap_owner" in row
        else _peak_overlap_owners(row["wide_profile"], hot, row["mapped_fovs"])
    )
    if cold_priority_scans:
        coverage = np.asarray(row["full_fov_coverage"])
        for scan in cold_priority_scans:
            for i, mapped in enumerate(row["mapped_fovs"]):
                if int(mapped["fov"].scan_index) != scan:
                    continue
                bounds = slice(int(mapped["row_top"]), int(mapped["row_bottom"]))
                selected = ~hot[bounds] & (coverage[bounds] > 1) & (owners[bounds] == -1)
                owners[bounds][selected] = i
    primary_rows = np.sum(
        np.clip(np.asarray(row["planar_image"], dtype=float), 0.0, None), axis=1
    )
    fit = _calibrate_centered_profile_to_fovs(
        hot.astype(float),
        primary_rows,
        row["mapped_fovs"],
        row["full_fov_targets"],
        row["full_binary_requested_amplitude"] if amplitude is None else amplitude,
        overlap_owner=owners,
    )
    return {**fit, "overlap_owner": owners}


def fit_floor_from_cold_outer_fovs(
    row: Mapping[str, Any], peak: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Limit hot/cold contrast using only external FOVs without a hot row.

    Both endpoint profiles satisfy the Siemens means; linear interpolation
    preserves them. Retain the largest feasible fraction of the original
    contrast and give the central FOV priority if constraints conflict.
    """
    if peak is None:
        peak = fit_peak_junction(row)
    original = np.asarray(peak["factors"], dtype=float)
    hot = np.asarray(row["full_hotspot_mask"], dtype=bool)
    targets = np.asarray(row["full_fov_targets"], dtype=float)
    fovs = row["mapped_fovs"]
    scan_ids = [int(fov["fov"].scan_index) for fov in fovs]
    bounds = [slice(int(fov["row_top"]), int(fov["row_bottom"])) for fov in fovs]
    has_hot = [bool(np.any(hot[region])) for region in bounds]
    sources = [
        i for i, scan in enumerate(scan_ids) if scan in (1, 3) and not has_hot[i]
    ]
    info: dict[str, Any] = {
        "factors": original,
        "floor": None,
        "source_scans": [scan_ids[i] for i in sources],
        "bounded_scans": [],
        "cold_priority_scans": [],
        "skipped_scans": {},
        "contrast_scale": 1.0,
    }
    if not sources:
        return info
    floor = float(np.min(targets[sources]))
    info["floor"] = floor
    zero = fit_peak_junction(row, amplitude=0.0)["factors"]
    covered = np.isfinite(original)

    def admissible_interval(
        minimum: np.ndarray, base: np.ndarray, endpoint: np.ndarray
    ) -> tuple[float, float] | None:
        # A tolerance covers the negligible sub-unit value from a Siemens
        # reference rounded to exactly 1.000 in the existing peak model.
        diff = minimum[covered] - base[covered]
        delta = endpoint[covered] - base[covered]
        steady = np.abs(delta) <= 1e-12
        if np.any(diff[steady] > 1e-12):
            return None
        lower = max(0.0, float(np.max(diff[delta > 1e-12] / delta[delta > 1e-12],
                                      initial=0.0)))
        upper = min(1.0, float(np.min(diff[delta < -1e-12] / delta[delta < -1e-12],
                                      initial=1.0)))
        return (lower, upper) if lower <= upper + 1e-12 else None

    minimum = np.full(hot.size, 1.0 - 1e-7)
    scale = 1.0
    endpoint = original
    for i in sorted(range(len(fovs)), key=lambda index: scan_ids[index] != 2):
        if not has_hot[i]:
            continue
        scan = scan_ids[i]
        if targets[i] < floor - 1e-12:
            info["skipped_scans"][scan] = "cible Siemens sous le plancher"
            continue
        candidate = minimum.copy()
        candidate[bounds[i]] = floor
        interval = admissible_interval(candidate, zero, endpoint)
        if interval is None:
            # Preserve hot ownership. Relax only the cold 50/50 rule by
            # preferring the already bounded FOVs, then the candidate FOV.
            priorities = (*info["bounded_scans"], scan)
            alternate = fit_peak_junction(row, cold_priority_scans=priorities)
            alternate_zero = fit_peak_junction(
                row, amplitude=0.0, cold_priority_scans=priorities
            )
            if max(np.max(np.abs(fit["residuals"]))
                   for fit in (alternate, alternate_zero)) <= 1e-9:
                interval = admissible_interval(
                    candidate, alternate_zero["factors"], alternate["factors"]
                )
                if interval is not None:
                    zero = alternate_zero["factors"]
                    endpoint = alternate["factors"]
                    info["cold_priority_scans"] = list(priorities)
        if interval is None:
            info["skipped_scans"][scan] = "incompatible avec la jonction et les cibles"
            continue
        minimum = candidate
        scale = float(np.clip(interval[1], 0.0, 1.0))
        info["bounded_scans"].append(scan)
    info["factors"] = endpoint if scale == 1.0 else zero + scale * (endpoint - zero)
    info["contrast_scale"] = scale
    return info


def estimate_full_fov_hotspot_profiles(
    wide_profile: np.ndarray,
    wide_image: np.ndarray,
    primary_image: np.ndarray,
    mapped_fovs: Sequence[Mapping[str, Any]],
    dtcf_values: Sequence[float],
    *,
    binary_amplitude: float,
    continuous_amplitude: float,
    hotspot_quantile: float = 0.90,
    soft_lower_quantile: float = 0.25,
    soft_upper_quantile: float = 0.90,
) -> dict[str, Any]:
    """Generalize the simple hotspot profiles over all three mapped FOVs."""
    profile = np.asarray(wide_profile, dtype=float)
    wide = np.asarray(wide_image, dtype=float)
    primary = np.asarray(primary_image, dtype=float)
    if wide.ndim != 2 or primary.ndim != 2 or wide.shape != primary.shape:
        raise ValueError("wide_image and primary_image must share one 2D shape")
    if profile.shape != (wide.shape[0],):
        raise ValueError("wide_profile must contain one value per planar row")
    if not 0.0 < hotspot_quantile < 1.0:
        raise ValueError("hotspot_quantile must lie between 0 and 1")

    positive_profile = np.clip(profile, 0.0, None)
    support = positive_profile >= 0.01 * float(np.max(positive_profile))
    active_indices = np.flatnonzero(support)
    if active_indices.size == 0:
        raise ValueError("The full-image row support is empty")
    hotspot_line_count = max(
        1,
        int(np.ceil((1.0 - hotspot_quantile) * active_indices.size)),
    )
    ordered_active = active_indices[
        np.argsort(positive_profile[active_indices], kind="stable")
    ]
    hotspot_indices = ordered_active[-hotspot_line_count:]
    hotspot_mask = np.zeros(profile.size, dtype=bool)
    hotspot_mask[hotspot_indices] = True

    active_values = positive_profile[active_indices]
    soft_low = float(np.quantile(active_values, soft_lower_quantile))
    soft_high = float(np.quantile(active_values, soft_upper_quantile))
    if soft_high <= soft_low:
        raise ValueError("The full-image profile has no usable hotness range")
    continuous_score = np.zeros(profile.size, dtype=float)
    continuous_score[support] = np.clip(
        (positive_profile[support] - soft_low) / (soft_high - soft_low),
        0.0,
        1.0,
    )

    top_ten_pixels = hot_zone_percentile_bands(
        wide,
        0,
        wide.shape[0],
        cumulative_percentages=(10.0,),
    ) > 0
    row_wide_counts = np.sum(np.clip(wide, 0.0, None), axis=1)
    row_top_ten_counts = np.sum(
        np.where(top_ten_pixels, np.clip(wide, 0.0, None), 0.0), axis=1
    )
    top_ten_fraction = np.divide(
        row_top_ten_counts,
        row_wide_counts,
        out=np.zeros_like(row_top_ten_counts, dtype=float),
        where=row_wide_counts > 0.0,
    )

    primary_rows = np.sum(np.clip(primary, 0.0, None), axis=1)
    binary_fit = _calibrate_centered_profile_to_fovs(
        hotspot_mask.astype(float),
        primary_rows,
        mapped_fovs,
        dtcf_values,
        binary_amplitude,
    )
    continuous_fit = _calibrate_centered_profile_to_fovs(
        continuous_score,
        primary_rows,
        mapped_fovs,
        dtcf_values,
        continuous_amplitude,
    )
    union_top = min(int(mapped["row_top"]) for mapped in mapped_fovs)
    union_bottom = max(int(mapped["row_bottom"]) for mapped in mapped_fovs)
    step_factors, _step_coverage = fov_mapping.build_dtcf_row_map(
        mapped_fovs,
        dtcf_values,
        profile.size,
        union_top,
        union_bottom,
    )
    return {
        "full_row_indices": np.arange(profile.size, dtype=int),
        "full_hotspot_mask": hotspot_mask,
        "full_hotspot_line_count": int(hotspot_line_count),
        "full_active_row_count": int(active_indices.size),
        "full_continuous_score": continuous_score,
        "full_top_ten_pixel_fraction": top_ten_fraction,
        "full_top_ten_pixel_counts": row_top_ten_counts,
        "full_binary_factors": binary_fit["factors"],
        "full_continuous_factors": continuous_fit["factors"],
        "full_fov_step_factors": step_factors,
        "full_fov_coverage": binary_fit["coverage"],
        "full_binary_fov_means": binary_fit["weighted_means"],
        "full_continuous_fov_means": continuous_fit["weighted_means"],
        "full_fov_targets": binary_fit["target_dtcf"],
        "full_binary_residuals": binary_fit["residuals"],
        "full_continuous_residuals": continuous_fit["residuals"],
        "full_binary_requested_amplitude": binary_fit["requested_amplitude"],
        "full_binary_applied_amplitude": binary_fit["applied_amplitude"],
        "full_continuous_requested_amplitude": continuous_fit[
            "requested_amplitude"
        ],
        "full_continuous_applied_amplitude": continuous_fit[
            "applied_amplitude"
        ],
        "full_binary_physical_solution": binary_fit["physical_solution"],
        "full_continuous_physical_solution": continuous_fit[
            "physical_solution"
        ],
        "full_union_top": union_top,
        "full_union_bottom": union_bottom,
    }


def as_pixel_timepoint(
    row: Mapping[str, Any], *, hotspot_quantile: float = 0.90,
) -> dict[str, Any]:
    """Use the same FOV solver with one entry per pixel instead of per row."""
    wide = np.clip(np.asarray(row["wide_spectrum_image"], dtype=float), 0.0, None)
    primary = np.asarray(row["planar_image"], dtype=float)
    height, width = wide.shape
    if primary.shape != wide.shape:
        raise ValueError("Planar wide-spectrum and primary images must share a shape")
    if not 0.0 < hotspot_quantile < 1.0:
        raise ValueError("hotspot_quantile must lie between 0 and 1")
    hot = hot_zone_percentile_bands(
        wide, 0, height, cumulative_percentages=(round(100 * (1 - hotspot_quantile), 10),),
    ) > 0
    support = wide >= 0.01 * np.max(wide)
    score = np.zeros_like(wide)
    low, high = np.quantile(wide[support], (0.25, 0.90))
    if high > low:
        score[support] = np.clip((wide[support] - low) / (high - low), 0, 1)

    fovs = row["mapped_fovs"]
    flat_fovs = [
        {**mapped,
         "row_top": int(mapped["row_top"]) * width,
         "row_bottom": int(mapped["row_bottom"]) * width}
        for mapped in fovs
    ]
    continuous = _calibrate_centered_profile_to_fovs(
        score.ravel(),
        np.clip(primary, 0.0, None).ravel(),
        flat_fovs,
        row["full_fov_targets"],
        row["full_continuous_requested_amplitude"],
    )
    if (
        np.nanmin(continuous["factors"]) < 1.0 - 1e-7
        or np.max(np.abs(continuous["residuals"])) > 1e-9
    ):
        raise ValueError(f"Unusable continuous pixel fit: {row['label']}")
    return {
        **row,
        "planar_image": primary.reshape(-1, 1),
        "mapped_fovs": flat_fovs,
        "plot_mapped_fovs": fovs,
        "full_hotspot_mask": hot.ravel(),
        "full_continuous_factors": np.maximum(1.0, continuous["factors"]),
        "full_fov_coverage": continuous["coverage"],
        "full_fov_step_factors": np.repeat(row["full_fov_step_factors"], width),
        "pixel_overlap_owner": _pixel_overlap_owners(wide, hot, fovs).ravel(),
        "pixel_hotness": score,
    }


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
    hotspot_quantile: float = 0.90,
    include_planar_rate_metadata: bool = False,
) -> dict[str, Any]:
    """Run the independent two-zone hotspot analysis for one cycle."""
    fov_result = fov_mapping.analyze_cycle(
        planar_dir,
        qspect_dir,
        patient_id,
        cycle_id,
        metadata_path=metadata_path,
    )
    scans_by_date: dict[str, list[Mapping[str, Any]]] = {}
    for scan in ac.sorted_planar_scans(Path(planar_dir)):
        date = _scan_date(scan)
        if date is not None:
            scans_by_date.setdefault(date, []).append(scan)

    timepoints: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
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
        images = candidates[0]["images"]
        rate_metadata = {}
        if include_planar_rate_metadata:
            try:
                duration = planar_processing.acquisition_duration_seconds(images)
                rate, _, _ = planar_processing.average_wide_spectrum_rate(images, duration)
                timing = planar_processing.planar_timing_from_dicom(images)
            except ValueError as error:
                qc_rows.append({
                    "patient_id": patient_id, "cycle_id": cycle_id,
                    "timepoint": timepoint["label"], "study_date": date,
                    "status": "invalid_planar_rate_metadata", "detail": str(error),
                })
                continue
            rate_metadata = {"global_rwo_mean_cps": rate, "local_dwell_time_s": timing.local_dwell_time_s}
        wide_profile = wide_spectrum_row_profile(images, smoothing_sigma_rows=smoothing_sigma_rows)
        wide_image = wide_spectrum_planar_image(images)
        estimate = estimate_two_zone_dtcf(
            wide_profile,
            timepoint["planar_image"],
            timepoint["mapped_fovs"],
            timepoint["dtcf_values"],
            hotspot_quantile=hotspot_quantile,
        )
        full_estimate = estimate_full_fov_hotspot_profiles(
            wide_profile,
            wide_image,
            timepoint["planar_image"],
            timepoint["mapped_fovs"],
            timepoint["dtcf_values"],
            binary_amplitude=max(
                0.0, estimate["hotspot_dtcf"] - estimate["baseline_dtcf"]
            ),
            continuous_amplitude=max(0.0, estimate["soft_amplitude"]),
            hotspot_quantile=hotspot_quantile,
        )
        result_row = {
            **timepoint,
            **estimate,
            **full_estimate,
            **rate_metadata,
            "wide_profile": wide_profile,
            "wide_spectrum_image": wide_image,
        }
        timepoints.append(result_row)
        summary_rows.append(
            {
                "patient_id": patient_id,
                "cycle_id": cycle_id,
                "timepoint": timepoint["label"],
                "study_date": date,
                "superior_target_dtcf": estimate["superior_target_dtcf"],
                "central_target_dtcf": estimate["central_target_dtcf"],
                "inferior_target_dtcf": estimate["inferior_target_dtcf"],
                "baseline_dtcf": estimate["baseline_dtcf"],
                "hotspot_dtcf": estimate["hotspot_dtcf"],
                "hotspot_quantile": estimate["hotspot_quantile"],
                "hotspot_line_count": estimate["hotspot_line_count"],
                "central_line_count": estimate["central_line_count"],
                "hotspot_primary_count_fraction": estimate[
                    "hotspot_primary_count_fraction"
                ],
                "soft_effective_hotness": estimate["soft_effective_hotness"],
                "soft_minimum_dtcf": estimate["soft_minimum_dtcf"],
                "soft_maximum_dtcf": estimate["soft_maximum_dtcf"],
                "reconstructed_central_dtcf": estimate[
                    "reconstructed_central_dtcf"
                ],
                "reconstruction_residual": estimate["reconstruction_residual"],
                "physical_solution": estimate["physical_solution"],
                "soft_reconstructed_central_dtcf": estimate[
                    "soft_reconstructed_central_dtcf"
                ],
                "soft_reconstruction_residual": estimate[
                    "soft_reconstruction_residual"
                ],
                "soft_physical_solution": estimate["soft_physical_solution"],
                "full_binary_max_abs_residual": float(
                    np.max(np.abs(full_estimate["full_binary_residuals"]))
                ),
                "full_continuous_max_abs_residual": float(
                    np.max(np.abs(full_estimate["full_continuous_residuals"]))
                ),
                "full_binary_applied_amplitude": full_estimate[
                    "full_binary_applied_amplitude"
                ],
                "full_continuous_applied_amplitude": full_estimate[
                    "full_continuous_applied_amplitude"
                ],
                "full_hotspot_line_count": full_estimate[
                    "full_hotspot_line_count"
                ],
                "full_active_row_count": full_estimate["full_active_row_count"],
            }
        )
        for fov_index, (target, binary_mean, continuous_mean) in enumerate(
            zip(
                full_estimate["full_fov_targets"],
                full_estimate["full_binary_fov_means"],
                full_estimate["full_continuous_fov_means"],
            ),
            start=1,
        ):
            summary_rows[-1].update(
                {
                    f"fov{fov_index}_target_dtcf": float(target),
                    f"fov{fov_index}_binary_weighted_mean": float(binary_mean),
                    f"fov{fov_index}_continuous_weighted_mean": float(
                        continuous_mean
                    ),
                }
            )
        primary_rows = np.sum(
            np.clip(np.asarray(timepoint["planar_image"], dtype=float), 0.0, None),
            axis=1,
        )
        for row_index in full_estimate["full_row_indices"]:
            row_index = int(row_index)
            row_rows.append(
                {
                    "patient_id": patient_id,
                    "cycle_id": cycle_id,
                    "timepoint": timepoint["label"],
                    "study_date": date,
                    "planar_row": row_index,
                    "wide_spectrum_profile": float(wide_profile[row_index]),
                    "primary_counts": float(primary_rows[row_index]),
                    "zone": (
                        "hotspot"
                        if bool(full_estimate["full_hotspot_mask"][row_index])
                        else "baseline"
                    ),
                    "top_10_pixel_count_fraction": float(
                        full_estimate["full_top_ten_pixel_fraction"][row_index]
                    ),
                    "two_zone_dtcf": float(
                        full_estimate["full_binary_factors"][row_index]
                    ),
                    "distributed_hotness_weight": float(
                        full_estimate["full_continuous_score"][row_index]
                    ),
                    "distributed_dtcf": float(
                        full_estimate["full_continuous_factors"][row_index]
                    ),
                    "fov_step_dtcf": float(
                        full_estimate["full_fov_step_factors"][row_index]
                    ),
                    "fov_coverage": int(
                        full_estimate["full_fov_coverage"][row_index]
                    ),
                }
            )
    return {
        "patient_id": patient_id,
        "cycle_id": cycle_id,
        "timepoints": timepoints,
        "summary_rows": summary_rows,
        "row_rows": row_rows,
        "qc_rows": qc_rows,
        "smoothing_sigma_rows": float(smoothing_sigma_rows),
        "hotspot_quantile": float(hotspot_quantile),
    }


def _plot_fov_strip(axis: plt.Axes, mapped_fovs: Sequence[Mapping[str, Any]]) -> None:
    """Mark single-FOV and shared rows at their original planar coordinates."""
    bounds = [
        (int(fov["row_top"]), int(fov["row_bottom"]), int(fov["fov"].scan_index))
        for fov in mapped_fovs
    ]
    edges = sorted({edge for top, bottom, _ in bounds for edge in (top, bottom)})
    strip = axis.inset_axes([0, -0.30, 1, 0.13], sharex=axis)
    strip.set_axis_off()
    for lo, hi in zip(edges, edges[1:]):
        scans = [index for top, bottom, index in bounds if top <= lo < bottom]
        if not scans:
            continue
        # Bounds use [top, bottom); draw at pixel edges, not at pixel centers.
        start, end = lo - 0.5, hi - 0.5
        overlap = len(scans) > 1
        strip.axvspan(
            start, end, facecolor="#BBC1C7" if overlap else "#EDF0F2",
            edgecolor="none",
        )
        if overlap:
            axis.axvspan(start, end, color="#BBC1C7", alpha=0.35, zorder=0)
        else:
            strip.text(
                (start + end) / 2, 0.5, f"FOV {scans[0]}",
                transform=strip.get_xaxis_transform(),
                ha="center", va="center", fontsize=11, color="#222222",
            )


def plot_two_zone_profiles(
    result: Mapping[str, Any],
    output_path: Path = PROFILE_FIGURE,
    *,
    floor_from_outer: bool = False,
    continuous: bool = False,
    junction_label: str = "",
    comparison_limits: Mapping[str, tuple[float, float]] | None = None,
) -> Path:
    """Compare both DTCF profiles over the mapped rows, without a twin axis."""
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No complete timepoint is available")
    ncols = min(2, len(rows))
    nrows = (len(rows) + ncols - 1) // ncols
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(11.2, 1.6 + 2.85 * nrows), squeeze=False,
    )
    # Display the same longitudinal window at each timepoint; keep the
    # original planar row coordinates and all mapped FOVs.
    left = min(row["full_union_top"] for row in rows)
    right = max(row["full_union_bottom"] for row in rows)
    padding = max(2, round(0.02 * (right - left)))
    xmax = max(len(row["full_row_indices"]) - 1 for row in rows)
    for axis, row in zip(axes.ravel(), rows):
        indices = np.asarray(row["full_row_indices"], dtype=int)
        factor_field = "full_continuous_factors" if continuous else "full_binary_factors"
        factors = np.asarray(row[factor_field], dtype=float)
        step_factors = np.asarray(row["full_fov_step_factors"], dtype=float)
        if floor_from_outer:
            try:
                factors = fit_two_zone_outer_floor(row)["factors"]
            except ValueError as error:
                factors = np.full_like(factors, np.nan)
                axis.text(
                    0.5, 0.96, str(error), transform=axis.transAxes,
                    ha="center", va="top", fontsize=11,
                    bbox={"facecolor": "white", "edgecolor": "none"},
                )
        axis.step(
            indices,
            step_factors,
            where="mid",
            color="#444444",
            linestyle=(0, (4, 4)),
            linewidth=1.8,
            zorder=3,
            label="Siemens par FOV",
        )
        if continuous:
            axis.plot(indices, factors, color="#6F4C9B", linewidth=2.6,
                      label="Profil continu")
        else:
            axis.step(
                indices,
                factors,
                where="mid",
                color="#D55E00",
                linewidth=2.6,
                label=(
                    "Deux zones — plancher externe"
                    if floor_from_outer else "Modèle à deux zones"
                ),
            )
        axis.set_xlim(max(0, left - padding), min(xmax, right - 1 + padding))
        if comparison_limits is not None:
            axis.set_ylim(*comparison_limits[row["label"]])
        axis.set_title(str(row["label"]).replace("Day", "J"), fontsize=16, loc="left")
        if note := row.get("junction_floor_note"):
            axis.set_title(note, fontsize=11, loc="right")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.tick_params(labelsize=12)
        axis.grid(axis="y", linestyle="--", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        _plot_fov_strip(axis, row["mapped_fovs"])
    for axis in axes.ravel()[len(rows):]:
        axis.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor="#BBC1C7", edgecolor="none"))
    labels.append("Chevauchement")
    height = figure.get_figheight()
    figure.legend(
        handles, labels, loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.53 / height),
        ncol=3, frameon=False, fontsize=12,
    )
    figure.supxlabel("Ligne de l’image planaire", fontsize=15)
    figure.supylabel("DTCF (échelle propre à chaque jour)", fontsize=14)
    figure.suptitle(
        "Correction du temps mort avec un plancher central"
        if floor_from_outer else "Profils de correction du temps mort" + junction_label,
        fontsize=21, fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.93 / height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def plot_binary_vs_distributed_profiles(
    result: Mapping[str, Any], output_path: Path = DISTRIBUTION_FIGURE
) -> Path:
    """Compare the all-FOV binary and continuous hotspot models."""
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No complete timepoint is available")
    figure, axes = plt.subplots(
        len(rows), 1, figsize=(12.2, max(4.2, 3.4 * len(rows))), squeeze=False
    )
    for axis, row in zip(axes.ravel(), rows):
        indices = np.asarray(row["full_row_indices"], dtype=int)
        binary = np.asarray(row["full_binary_factors"], dtype=float)
        distributed = np.asarray(row["full_continuous_factors"], dtype=float)
        step_factors = np.asarray(row["full_fov_step_factors"], dtype=float)
        axis.step(
            indices,
            binary,
            where="mid",
            color="#D55E00",
            linewidth=2.1,
            alpha=0.80,
            label="Deux zones",
        )
        axis.plot(
            indices,
            distributed,
            color="#6F4C9B",
            linewidth=2.8,
            label="Distribution continue",
        )
        axis.step(
            indices,
            step_factors,
            where="mid",
            color="#555555",
            linestyle="--",
            linewidth=2.0,
            label="DTCF Siemens par FOV",
        )
        axis.set_ylabel(f"{row['label']}\nDTCF", fontsize=14)
        axis.tick_params(labelsize=12)
        axis.grid(axis="y", linestyle="--", alpha=0.25)
        axis.spines["top"].set_visible(False)
    handles_1, labels_1 = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(
        handles_1,
        labels_1,
        frameon=False,
        fontsize=11,
        ncol=3,
    )
    axes[-1, 0].set_xlabel("Ligne de l’image planaire", fontsize=15)
    figure.suptitle(
        "Les deux profils redistribuent les DTCF dans l’union des trois FOV",
        fontsize=21,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def plot_hot_regions_on_planar(
    result: Mapping[str, Any], output_path: Path = PLANAR_HOT_REGION_FIGURE
) -> Path:
    """Overlay full-image line hotspots and all mapped FOV boundaries."""
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No complete timepoint is available")
    ncols = 2
    nrows = int(np.ceil(len(rows) / ncols))
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(8.8, max(6.2, 5.7 * nrows)),
        squeeze=False,
    )
    for axis, row in zip(axes.ravel(), rows):
        image = np.asarray(row["planar_image"], dtype=float)
        positive = image[np.isfinite(image) & (image > 0.0)]
        vmax = 1.0 if positive.size == 0 else float(np.percentile(positive, 99.5))
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=vmax, aspect="auto")
        fov_boundaries = sorted(
            {
                int(mapped[boundary])
                for mapped in row["mapped_fovs"]
                for boundary in ("row_top", "row_bottom")
            }
        )
        for boundary in fov_boundaries:
            axis.axhline(
                boundary,
                color="#56B4E9",
                linestyle="--",
                linewidth=1.2,
            )
        hotspot_indices = np.asarray(row["full_row_indices"], dtype=int)[
            np.asarray(row["full_hotspot_mask"], dtype=bool)
        ]
        if hotspot_indices.size:
            starts = [int(hotspot_indices[0])]
            ends: list[int] = []
            for previous, current in zip(hotspot_indices[:-1], hotspot_indices[1:]):
                if int(current) != int(previous) + 1:
                    ends.append(int(previous))
                    starts.append(int(current))
            ends.append(int(hotspot_indices[-1]))
            for start, end in zip(starts, ends):
                axis.axhspan(
                    start - 0.5,
                    end + 0.5,
                    color="#F0E442",
                    alpha=0.35,
                    linewidth=1.8,
                    edgecolor="#D55E00",
                )
        axis.set_ylim(image.shape[0] - 0.5, -0.5)
        axis.set_title(
            f"{row['label']} — {hotspot_indices.size} lignes chaudes",
            fontsize=16,
            fontweight="bold",
        )
        axis.set_xticks([])
        axis.set_ylabel("Ligne planaire", fontsize=14)
        axis.tick_params(axis="y", labelsize=12)
    for axis in axes.ravel()[len(rows) :]:
        axis.axis("off")
    from matplotlib.patches import Patch

    handles = [
        plt.Line2D(
            [0],
            [0],
            color="#56B4E9",
            linestyle="--",
            linewidth=1.8,
            label="Limites des trois FOV",
        ),
        Patch(
            facecolor="#F0E442",
            edgecolor="#D55E00",
            alpha=0.45,
            label="Région chaude",
        ),
    ]
    figure.suptitle(
        "Les lignes chaudes sont recherchées sur toute l’image planaire",
        fontsize=21,
        fontweight="bold",
    )
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        frameon=False,
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def plot_hot_zone_percentile_map(
    result: Mapping[str, Any], output_path: Path = PLANAR_HOT_ISODOSE_FIGURE,
    *,
    pixel_mask_only: bool = False,
) -> Path:
    """Overlay four isodose-like high-count bands on wide-spectrum images."""
    from matplotlib.colors import BoundaryNorm, ListedColormap, PowerNorm
    from matplotlib.patches import Patch

    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No complete timepoint is available")
    ncols = 2
    nrows = int(np.ceil(len(rows) / ncols))
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(9.8, max(6.4, 5.9 * nrows)),
        squeeze=False,
    )
    band_colors = ["#FEE08B", "#FDAE61", "#F46D43", "#B2182B"]
    band_labels = [
        "20–25 % suivants",
        "15–20 % suivants",
        "10–15 % suivants",
        "10 % les plus intenses",
    ]
    if pixel_mask_only:
        fraction = round(100 * (1 - result["hotspot_quantile"]), 8)
        band_colors = ["#B2182B"]
        band_labels = [f"{fraction:g} % des pixels les plus intenses"]
    cmap = ListedColormap(band_colors)
    norm = BoundaryNorm(np.arange(0.5, len(band_colors) + 1.5), cmap.N)
    for axis, row in zip(axes.ravel(), rows):
        image = np.asarray(row["wide_spectrum_image"], dtype=float)
        positive = image[np.isfinite(image) & (image > 0.0)]
        vmax = 1.0 if positive.size == 0 else float(np.percentile(positive, 99.5))
        axis.imshow(
            image,
            cmap="gray",
            norm=PowerNorm(gamma=0.55, vmin=0.0, vmax=vmax),
            aspect="auto",
        )
        central_top = int(row["central_top"])
        central_bottom = int(row["central_bottom"])
        labels = (
            row["full_hotspot_mask"].reshape(image.shape)
            if pixel_mask_only else hot_zone_percentile_bands(image, 0, image.shape[0])
        )
        overlay = np.ma.masked_where(labels == 0, labels)
        axis.imshow(
            overlay,
            cmap=cmap,
            norm=norm,
            alpha=0.62,
            interpolation="nearest",
            aspect="auto",
        )
        axis.axhline(
            central_top,
            color="#56B4E9",
            linestyle="--",
            linewidth=1.4,
        )
        axis.axhline(
            central_bottom,
            color="#56B4E9",
            linestyle="--",
            linewidth=1.4,
        )
        axis.set_ylim(image.shape[0] - 0.5, -0.5)
        axis.set_title(str(row["label"]), fontsize=16, fontweight="bold")
        axis.set_xticks([])
        axis.set_ylabel("Ligne planaire", fontsize=14)
        axis.tick_params(axis="y", labelsize=12)
    for axis in axes.ravel()[len(rows) :]:
        axis.axis("off")
    handles = [
        Patch(facecolor=color, edgecolor="none", alpha=0.78, label=label)
        for color, label in zip(band_colors[::-1], band_labels[::-1])
    ]
    handles.append(
        plt.Line2D(
            [0],
            [0],
            color="#56B4E9",
            linestyle="--",
            linewidth=1.8,
            label="Limites du FOV central",
        )
    )
    figure.suptitle(
        "Les régions chaudes sont classées sur l’ensemble de l’image planaire",
        fontsize=20,
        fontweight="bold",
    )
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.89))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def plot_baseline_hotspot_estimates(
    result: Mapping[str, Any], output_path: Path = ESTIMATE_FIGURE,
    *,
    continuous: bool = False,
    junction_label: str = "",
    upper_percent: float | None = None,
) -> Path:
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No two-zone estimate is available")
    x = np.arange(len(rows), dtype=float)
    labels = [str(row["label"]).replace("Day", "J") for row in rows]
    figure, axis = plt.subplots(figsize=(max(9.0, 2.0 * len(rows)), 5.4))
    cold_means: list[float] = []
    target_means: list[float] = []
    hot_means: list[float] = []
    factor_field = "full_continuous_factors" if continuous else "full_binary_factors"
    for row in rows:
        factors = np.asarray(row[factor_field], dtype=float)
        targets = np.asarray(row["full_fov_step_factors"], dtype=float)
        coverage = np.asarray(row["full_fov_coverage"], dtype=int) > 0
        hot = np.asarray(row["full_hotspot_mask"], dtype=bool)
        weights = np.sum(
            np.clip(np.asarray(row["planar_image"], dtype=float), 0.0, None),
            axis=1,
        )

        def weighted_mean(values: np.ndarray, mask: np.ndarray) -> float:
            valid = mask & np.isfinite(values)
            local_weights = weights[valid]
            if not np.any(valid):
                return float("nan")
            if float(np.sum(local_weights)) <= 0.0:
                local_weights = np.ones(int(np.sum(valid)), dtype=float)
            return float(np.average(values[valid], weights=local_weights))

        cold_means.append(weighted_mean(factors, coverage & ~hot))
        target_means.append(weighted_mean(targets, coverage))
        hot_means.append(weighted_mean(factors, coverage & hot))
    scenarios = (
        ("Siemens par FOV", np.asarray(target_means), "#777777"),
        ("Pixels non chauds" if result.get("pixel_based") else "Lignes non chaudes",
         np.asarray(cold_means), "#0072B2"),
        ("Pixels chauds" if result.get("pixel_based") else "Lignes chaudes",
         np.asarray(hot_means), "#D55E00"),
    )
    width = 0.22
    decimals = 2 if junction_label else 1
    label_suffix = "" if junction_label else " %"
    for offset, (label, values, color) in enumerate(scenarios):
        gain = 100.0 * (values - 1.0)
        bars = axis.bar(
            x + (offset - 1) * 0.28,
            gain,
            width=width,
            color=color,
            edgecolor="#333333",
            linewidth=0.7,
            label=label,
        )
        axis.bar_label(
            bars,
            labels=[
                f"{value:.{decimals}f}".replace(".", ",") + label_suffix if np.isfinite(value)
                else "" for value in gain
            ],
            padding=4,
            fontsize=11,
        )
    axis.set_xticks(x, labels, fontsize=13)
    axis.tick_params(axis="y", labelsize=13)
    axis.set_ylabel("Hausse des comptes primaires (%)", fontsize=15)
    axis.margins(y=0.14)
    if upper_percent is not None:
        axis.set_ylim(0.0, upper_percent)
    figure.suptitle(
        ("Correction moyenne par groupe" + junction_label)
        if junction_label else "Correction moyenne des lignes chaudes et non chaudes",
        fontsize=20, fontweight="bold",
    )
    axis.grid(axis="y", linestyle="--", alpha=0.25)
    axis.set_axisbelow(True)
    handles, legend_labels = axis.get_legend_handles_labels()
    figure.legend(
        handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.90),
        frameon=False, fontsize=12, ncol=3,
    )
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout(rect=(0, 0, 1, 0.82))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def _profile_fov_means(
    row: Mapping[str, Any], factor_field: str = "full_binary_factors"
) -> np.ndarray:
    """Measure FOV means directly from the profile used in the plotted variant."""
    factors = np.asarray(row[factor_field], dtype=float)
    counts = np.sum(
        np.clip(np.asarray(row["planar_image"], dtype=float), 0.0, None), axis=1
    )
    values = []
    for fov in row["mapped_fovs"]:
        bounds = slice(int(fov["row_top"]), int(fov["row_bottom"]))
        weights = counts[bounds]
        values.append(
            np.average(factors[bounds], weights=weights)
            if np.sum(weights) > 0.0 else np.mean(factors[bounds])
        )
    return np.asarray(values)


def plot_central_balance_validation(
    result: Mapping[str, Any],
    output_path: Path = VALIDATION_FIGURE,
    *,
    continuous: bool = False,
    junction_label: str = "",
) -> Path:
    rows = list(result["timepoints"])
    if not rows:
        raise ValueError("No two-zone validation is available")
    labels = [str(row["label"]).replace("Day", "J") for row in rows]
    target = 100.0 * (np.asarray([row["full_fov_targets"] for row in rows]) - 1.0)
    factor_field = "full_continuous_factors" if continuous else "full_binary_factors"
    reconstructed = 100.0 * (
        np.asarray([_profile_fov_means(row, factor_field) for row in rows]) - 1.0
    )
    x = np.arange(len(labels), dtype=float)
    figure, axes = plt.subplots(
        1, target.shape[1], figsize=(11.5, 4.6), sharey=True, squeeze=False,
    )
    width = 0.33
    ymax = max(0.1, 1.14 * float(np.max(target)))
    for i, axis in enumerate(axes[0]):
        axis.bar(x - width / 2, target[:, i], width=width, color="#777777",
                 label="Référence Siemens")
        axis.bar(x + width / 2, reconstructed[:, i], width=width,
                 color="#6F4C9B" if continuous else "#D55E00",
                 label="Moyenne de la carte" if result.get("pixel_based") else "Moyenne du profil")
        scan_index = rows[0]["mapped_fovs"][i]["fov"].scan_index
        axis.set_title(f"FOV {scan_index}", fontsize=16, fontweight="bold")
        axis.set_xticks(x, labels, fontsize=12)
        axis.tick_params(axis="y", labelsize=12)
        axis.set_ylim(0.0, ymax)
        axis.grid(axis="y", linestyle="--", alpha=0.25)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Correction moyenne (%)", fontsize=15)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.9),
                  ncol=2, frameon=False, fontsize=12)
    figure.suptitle("Correction moyenne par FOV" + junction_label,
                   fontsize=20, fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.80))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def required_hotspot_dtcf(
    target_dtcf: float,
    hot_counts: float,
    non_hot_counts: float,
    non_hot_dtcf: np.ndarray | float,
) -> np.ndarray:
    """Return the hotspot DTCF required to preserve a weighted FOV mean."""
    hot_counts = float(hot_counts)
    non_hot_counts = float(non_hot_counts)
    if hot_counts <= 0.0:
        raise ValueError("hot_counts must be positive")
    if non_hot_counts < 0.0:
        raise ValueError("non_hot_counts cannot be negative")
    baseline = np.asarray(non_hot_dtcf, dtype=float)
    total_counts = hot_counts + non_hot_counts
    return (
        float(target_dtcf) * total_counts - baseline * non_hot_counts
    ) / hot_counts


def fit_two_zone_outer_floor(row: Mapping[str, Any]) -> dict[str, Any]:
    """Use the outer non-hot share of the correction as the central floor.

    This is an exploratory constraint, not an estimate of measured local loss.
    The central region takes priority in overlaps. On outer-only rows, rescale
    the original profile's excess above one to close each outer count balance.
    """
    counts = np.sum(
        np.clip(np.asarray(row["planar_image"], dtype=float), 0.0, None), axis=1
    )
    hot = np.asarray(row["full_hotspot_mask"], dtype=bool)
    previous = np.asarray(row["full_binary_factors"], dtype=float)
    targets = np.asarray(row["full_fov_targets"], dtype=float)
    mapped_fovs = row["mapped_fovs"]
    if len(mapped_fovs) != 3:
        raise ValueError("Trois FOV sont nécessaires")
    indices = np.arange(counts.size)
    coverage = [
        (indices >= mapped["row_top"]) & (indices < mapped["row_bottom"])
        for mapped in mapped_fovs
    ]
    upper, center, lower = coverage
    if np.any(upper & lower):
        raise ValueError("Chevauchement direct des FOV externes")
    totals = np.asarray([np.sum(counts[mask]) for mask in coverage])
    if np.any(totals <= 0.0):
        raise ValueError("Comptes primaires absents dans un FOV")
    non_hot_counts = np.asarray([np.sum(counts[mask & ~hot]) for mask in coverage])
    outer = [0, 2]
    outer_gains = (targets[outer] - 1.0) * non_hot_counts[outer] / totals[outer]
    floor = 1.0 + float(np.average(outer_gains, weights=totals[outer]))
    if floor > targets[1] + 1e-10:
        raise ValueError("Plancher supérieur à la cible centrale")

    factors = np.full_like(counts, np.nan)
    hot_counts = float(np.sum(counts[center & hot]))
    cold_counts = float(non_hot_counts[1])
    if hot_counts > 0.0 and cold_counts > 0.0:
        central_hot = float(required_hotspot_dtcf(targets[1], hot_counts, cold_counts, floor))
        factors[center & ~hot] = floor
        factors[center & hot] = central_hot
    else:
        # A single class carries the central counts, so its factor is the
        # target (the floor is a lower bound rather than a second datum).
        central_hot = float(targets[1]) if hot_counts > 0.0 else float("nan")
        factors[center] = targets[1]

    for i in outer:
        shared = coverage[i] & center
        exclusive = coverage[i] & ~center
        budget = totals[i] * (targets[i] - 1.0) - np.dot(
            counts[shared], factors[shared] - 1.0
        )
        if budget < -1e-10 * totals[i]:
            raise ValueError(f"Correction du chevauchement trop forte (FOV {i + 1})")
        budget = max(0.0, float(budget))
        original_gain = np.maximum(previous[exclusive] - 1.0, 0.0)
        original_budget = float(np.dot(counts[exclusive], original_gain))
        exclusive_counts = float(np.sum(counts[exclusive]))
        if original_budget > 0.0:
            factors[exclusive] = 1.0 + original_gain * (budget / original_budget)
        elif exclusive_counts > 0.0:
            factors[exclusive] = 1.0 + budget / exclusive_counts
        elif budget <= 1e-10 * totals[i]:
            factors[exclusive] = 1.0
        else:
            raise ValueError(f"Comptes hors chevauchement absents (FOV {i + 1})")

    means = np.asarray(
        [np.average(factors[mask], weights=counts[mask]) for mask in coverage]
    )
    return {
        "factors": factors,
        "fov_means": means,
        "outer_hot_fractions": 1.0 - non_hot_counts[outer] / totals[outer],
        "outer_non_hot_gains": outer_gains,
        "central_floor": floor,
        "central_hot_factor": central_hot,
    }


def hotspot_baseline_sensitivity_rows(
    result: Mapping[str, Any],
    *,
    baseline_min: float = 1.0,
    baseline_max: float | None = None,
    samples: int = 101,
) -> list[dict[str, Any]]:
    """Sweep the non-hot factor up to equality with the required hot factor."""
    if baseline_min < 1.0 or samples < 2:
        raise ValueError("Need a baseline of at least one and at least two samples")
    rows: list[dict[str, Any]] = []
    for timepoint in result["timepoints"]:
        primary_rows = np.sum(
            np.clip(np.asarray(timepoint["planar_image"], dtype=float), 0.0, None),
            axis=1,
        )
        hot_mask = np.asarray(timepoint["full_hotspot_mask"], dtype=bool)
        targets = np.asarray(timepoint["full_fov_targets"], dtype=float)
        for fov_index, (mapped, target) in enumerate(
            zip(timepoint["mapped_fovs"], targets), start=1
        ):
            top = int(mapped["row_top"])
            bottom = int(mapped["row_bottom"])
            local_hot = hot_mask[top:bottom]
            local_counts = primary_rows[top:bottom]
            hot_counts = float(np.sum(local_counts[local_hot]))
            non_hot_counts = float(np.sum(local_counts[~local_hot]))
            if hot_counts <= 0.0:
                continue
            # The FOV mean lies between the hot and non-hot factors. Do not
            # extrapolate to scenarios in which the non-hot factor is larger.
            stop = float(target) if baseline_max is None else min(float(target), baseline_max)
            if stop < baseline_min:
                continue
            baselines = np.linspace(baseline_min, stop, samples if stop > baseline_min else 1)
            required = required_hotspot_dtcf(
                float(target), hot_counts, non_hot_counts, baselines
            )
            if stop == target:
                required[-1] = target
            for baseline, hotspot in zip(baselines, required):
                rows.append(
                    {
                        "patient_id": result["patient_id"],
                        "cycle_id": result["cycle_id"],
                        "timepoint": timepoint["label"],
                        "study_date": timepoint["study_date"],
                        "fov_index": fov_index,
                        "target_dtcf": float(target),
                        "hot_primary_counts": hot_counts,
                        "non_hot_primary_counts": non_hot_counts,
                        "hot_count_fraction": hot_counts
                        / (hot_counts + non_hot_counts),
                        "imposed_non_hot_dtcf": float(baseline),
                        "required_hot_dtcf": float(hotspot),
                        "physical_hot_dtcf": bool(hotspot >= 1.0),
                    }
                )
    return rows


def plot_hotspot_dtcf_vs_non_hot_baseline(
    result: Mapping[str, Any],
    output_path: Path = BASELINE_SENSITIVITY_FIGURE,
) -> Path:
    """Show how the inferred hot DTCF depends on the non-hot assumption."""
    timepoints = list(result["timepoints"])
    if not timepoints:
        raise ValueError("No timepoint is available for baseline sensitivity")
    sensitivity = hotspot_baseline_sensitivity_rows(result)
    ncols = 2
    nrows = int(np.ceil(len(timepoints) / ncols))
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(12.6, max(6.2, 5.0 * nrows)),
        squeeze=False,
    )
    colors = ("#0072B2", "#D55E00", "#009E73")
    hot_label, cold_label = (
        ("pixels chauds", "pixels non chauds") if result.get("pixel_based")
        else ("lignes chaudes", "lignes non chaudes")
    )

    def factor_as_percent(value: float, _position: int) -> str:
        gain = round(100.0 * (value - 1.0), 4) or 0.0
        return f"{gain:g}".replace(".", ",") + " %"

    for axis, timepoint in zip(axes.ravel(), timepoints):
        local = [
            row for row in sensitivity if row["timepoint"] == timepoint["label"]
        ]
        missing_hot_fovs: list[str] = []
        end = max((record["imposed_non_hot_dtcf"] for record in local), default=1.0)
        axis.plot(
            [1.0, end], [1.0, end], color="#555555", linestyle="--",
            linewidth=1.3, label="Chaud = non chaud",
        )
        for fov_index, color in enumerate(colors, start=1):
            curve = [row for row in local if row["fov_index"] == fov_index]
            if not curve:
                missing_hot_fovs.append(str(fov_index))
                continue
            x = np.asarray([row["imposed_non_hot_dtcf"] for row in curve])
            y = np.asarray([row["required_hot_dtcf"] for row in curve])
            axis.plot(
                x, y,
                color=color,
                linewidth=2.8,
                marker="o", markevery=[-1], markersize=4.5,
                label=f"FOV {fov_index}",
            )
        if end > 1.0:
            axis.set_xlim(1.0, end + 0.05 * (end - 1.0))
            axis.set_ylim(bottom=1.0)
        axis.set_title(str(timepoint["label"]).replace("Day", "J"),
                       fontsize=17, fontweight="bold")
        axis.xaxis.set_major_formatter(FuncFormatter(factor_as_percent))
        axis.yaxis.set_major_formatter(FuncFormatter(factor_as_percent))
        axis.set_xlabel(f"Correction imposée — {cold_label} (%)", fontsize=14)
        axis.set_ylabel(f"Correction requise — {hot_label} (%)", fontsize=14)
        if missing_hot_fovs:
            axis.text(
                0.02,
                0.06,
                f"Sans {hot_label} : FOV " + ", ".join(missing_hot_fovs),
                transform=axis.transAxes,
                fontsize=10,
                color="#333333",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            )
        axis.tick_params(labelsize=11)
        axis.grid(linestyle="--", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.ravel()[len(timepoints) :]:
        axis.axis("off")
    legend = {}
    for axis in axes.ravel():
        handles, labels = axis.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    labels = [name for name in ("FOV 1", "FOV 2", "FOV 3", "Chaud = non chaud")
              if name in legend]
    figure.legend(
        [legend[name] for name in labels],
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=len(labels),
        frameon=False,
        fontsize=12,
    )
    figure.suptitle(
        f"Sensibilité à la correction des {cold_label}",
        fontsize=20,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output_path


def write_report(result: Mapping[str, Any], output_path: Path = REPORT_PATH) -> Path:
    lines = [
        "Estimation simple du DTCF des lignes chaudes sur les trois FOV",
        "=" * 67,
        "",
        "Méthode indépendante du modèle ligne par ligne",
        "------------------------------------------------",
        "1. Profil longitudinal issu de la somme des quatre fenêtres, puis moyenne arithmétique AP/PA.",
        f"2. Lissage gaussien du profil (sigma = {result['smoothing_sigma_rows']:.1f} lignes).",
        f"3. Lignes chaudes = {(1.0 - result['hotspot_quantile']) * 100.0:.0f} % des lignes actives les plus intenses de l'image complète.",
        "4. Le classement principal utilise le total large spectre de la ligne; la fraction provenant des pixels top 10 % est conservée comme contrôle complémentaire.",
        "5. Le modèle binaire reçoit un niveau plus élevé sur les lignes chaudes.",
        "6. Variante distribuée : le profil large spectre est converti en poids continu entre les quantiles 25 % et 90 %.",
        "7. Pour chaque modèle, un offset local par FOV est résolu; les offsets sont moyennés dans les chevauchements.",
        "8. La moyenne pondérée par les comptes primaires est contrainte à retrouver séparément le DTCF Siemens de chacun des trois FOV.",
        "9. Aucun DTCF n'est extrapolé hors de l'union des trois FOV, faute de cible Siemens locale.",
        "",
        "Limites",
        "-------",
        "Le seuil de hotspot est opérationnel et non anatomique.",
        "Une ligne contenant un rein n'est donc pas nécessairement classée chaude si son total reste inférieur aux autres lignes corporelles.",
        "Retrouver les trois DTCF est imposé par construction et constitue un contrôle algébrique, pas une validation locale indépendante.",
        "Le modèle binaire n'utilise ni tau ni le modèle paralysable.",
        "La variante distribuée produit plusieurs niveaux, mais demeure une interpolation simple guidée par les comptes et non une calibration locale.",
        "Un DTCF non chaud de 1,000 représente un scénario limite sans perte locale; il ne découle pas directement des données Siemens.",
        "La figure 07 fait varier le DTCF non chaud de 1,000 jusqu'au point où il rejoint le DTCF chaud requis pour préserver la moyenne de chaque FOV. Ce point correspond à un DTCF uniforme, pas à une mesure du temps mort local.",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def plot_pixel_dtcf_map(
    result: Mapping[str, Any], output_path: Path, *, continuous: bool = False,
    junction_label: str = "", comparison_limits: Mapping[str, tuple[float, float]],
) -> Path:
    """Display the 2D correction with a colour range shared across methods."""
    from matplotlib.colors import PowerNorm

    rows = result["timepoints"]
    figure, axes = plt.subplots(
        1, len(rows), figsize=(max(4.5, 2.6 * len(rows) + 1.05), 7.2),
        squeeze=False, layout="constrained",
    )
    field = "full_continuous_factors" if continuous else "full_binary_factors"
    maximum = max(0.1, 100 * (max(hi for _, hi in comparison_limits.values()) - 1.0))
    for axis, row in zip(axes[0], rows):
        wide = row["wide_spectrum_image"]
        support = wide >= 0.01 * float(np.max(wide))
        axis.imshow(
            wide, cmap="gray", interpolation="nearest",
            norm=PowerNorm(gamma=0.55, vmin=0, vmax=float(np.quantile(wide[support], 0.995))),
        )
        gains = 100 * (row[field].reshape(wide.shape) - 1.0)
        image = axis.imshow(
            np.ma.masked_where(~support | ~np.isfinite(gains), gains),
            cmap="viridis", vmin=0, vmax=maximum, interpolation="nearest",
        )
        edges = {
            int(mapped[edge]) for mapped in row["plot_mapped_fovs"]
            for edge in ("row_top", "row_bottom")
        }
        for edge in sorted(edges):
            axis.axhline(edge - 0.5, color="white", lw=0.8, ls="--", alpha=0.85)
        axis.set_title(str(row["label"]).replace("Day", "J"), fontsize=17, fontweight="bold")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_ylim(wide.shape[0] - 0.5, -0.5)
    colorbar = figure.colorbar(image, ax=axes.ravel().tolist(), shrink=0.84, pad=0.025)
    colorbar.set_label("Hausse des comptes primaires (%)", fontsize=14)
    colorbar.ax.tick_params(labelsize=12)
    figure.suptitle("Correction du temps mort par pixel" + junction_label,
                    fontsize=19, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, facecolor="white")
    plt.close(figure)
    return output_path


def junction_factors(
    row: Mapping[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return the exact three factor arrays used by the hotspot figures."""
    peak = fit_peak_junction(row)
    if (
        np.nanmin(peak["factors"]) < 1.0 - 1e-7
        or np.max(np.abs(peak["residuals"])) > 1e-9
    ):
        raise ValueError(f"Unusable peak junction fit: {row['label']}")
    bounded = fit_floor_from_cold_outer_fovs(row, peak)
    return {
        "pic": np.maximum(1.0, peak["factors"]),
        "plancher": np.maximum(1.0, bounded["factors"]),
        "continu": row["full_continuous_factors"],
    }, bounded


def save_junction_comparison(result: Mapping[str, Any], output_dir: Path) -> list[Path]:
    """Save matching profiles, summary bars and FOV checks for each variant."""
    peak_rows: list[dict[str, Any]] = []
    floor_rows: list[dict[str, Any]] = []
    pixel_based = bool(result.get("pixel_based"))
    units, hot_units, cold_units = (
        ("pixels", "pixels chauds", "pixels non chauds") if pixel_based
        else ("lignes", "lignes chaudes", "lignes non chaudes")
    )
    profile_plot = plot_pixel_dtcf_map if pixel_based else plot_two_zone_profiles
    profile_name = "01_carte_dtcf_pixel.png" if pixel_based else PROFILE_FIGURE.name
    floor_log: list[str] = [
        f"Plancher = plus petit DTCF Siemens des FOV 1 et 3 ne contenant pas de {hot_units}.",
        f"Une borne est testée sur l'ensemble des {units} du FOV contenant une zone chaude.",
        f"La jonction des {hot_units} reste guidée par le pic.",
        f"Si nécessaire, le FOV borné a priorité sur les {cold_units} du chevauchement.",
        "Les moyennes Siemens restent inchangées par construction.",
        "En l'absence de source externe ou si la borne est incompatible, elle n'est pas imposée.",
        "",
    ]
    limits: dict[str, tuple[float, float]] = {}
    controls: list[dict[str, Any]] = []
    data_paths: list[Path] = []
    for row in result["timepoints"]:
        factors, bounded = junction_factors(row)
        peak_display = factors["pic"]
        floor_display = factors["plancher"]
        applied = ", ".join(map(str, bounded["bounded_scans"]))
        floor = bounded["floor"]
        note = (
            f"Plancher {floor:.3f} · FOV {applied}".replace(".", ",")
            if applied else "Sans borne ajoutée"
        )
        sources = ", ".join(map(str, bounded["source_scans"])) or "aucun"
        skipped = "; ".join(f"FOV {i}: {why}" for i, why in bounded["skipped_scans"].items())
        floor_log.append(
            f"{row['label']}: sources={sources}; borne={floor}; FOV bornés={applied or 'aucun'}; "
            f"fraction du contraste conservée={bounded['contrast_scale']:.4f}; "
            f"priorité dans les chevauchements froids={bounded['cold_priority_scans']}"
            + (f"; non imposée: {skipped}" if skipped else "")
        )
        peak_row = {**row, "full_binary_factors": peak_display}
        floor_row = {
            **row, "full_binary_factors": floor_display, "junction_floor_note": note,
        }
        peak_rows.append(peak_row)
        floor_rows.append(floor_row)
        if pixel_based:
            shape = row["wide_spectrum_image"].shape
            data = output_dir / "cartes_numeriques" / f"{row['label']}.npz"
            data.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                data,
                pic=peak_display.reshape(shape),
                plancher=floor_display.reshape(shape),
                continu=row["full_continuous_factors"].reshape(shape),
                siemens_par_fov=row["full_fov_step_factors"].reshape(shape),
                couverture=row["full_fov_coverage"].reshape(shape),
                chaud=row["full_hotspot_mask"].reshape(shape),
                score=row["pixel_hotness"],
            )
            data_paths.append(data)
            primary = np.clip(row["planar_image"][:, 0], 0.0, None)
            for method, candidate, field in (
                ("pic", peak_row, "full_binary_factors"),
                ("plancher", floor_row, "full_binary_factors"),
                ("continu", row, "full_continuous_factors"),
            ):
                means = _profile_fov_means(candidate, field)
                for fov, target, mean in zip(row["mapped_fovs"], row["full_fov_targets"], means):
                    if not np.isclose(mean, target, atol=1e-7, rtol=0):
                        raise ValueError(f"Pixel DTCF did not recover Siemens target: {row['label']}/{method}")
                    s = slice(fov["row_top"], fov["row_bottom"])
                    local = primary[s]
                    total = float(local.sum())
                    controls.append({
                        "timepoint": row["label"], "study_date": row["study_date"],
                        "method": method, "fov": fov["fov"].scan_index,
                        "target_dtcf": float(target), "recovered_dtcf": float(mean),
                        "dtcf_residual": float(mean - target),
                        "hot_primary_fraction": (
                            float(local[row["full_hotspot_mask"][s]].sum()) / total
                            if total > 0 else float("nan")
                        ),
                    })
        profiles = np.concatenate(
            (row["full_continuous_factors"], row["full_fov_step_factors"],
             peak_display, floor_display)
        )
        lo, hi = float(np.nanmin(profiles)), float(np.nanmax(profiles))
        pad = 0.05 * max(hi - lo, 1e-4)
        limits[row["label"]] = (lo - pad, hi + pad)

    bar_top = max(0.1, 115.0 * (max(hi for _, hi in limits.values()) - 1.0))
    paths: list[Path] = []
    for name, label, rows in (
        ("01_pic_le_plus_proche", " — jonction par pic", peak_rows),
        ("02_plancher_strict", " — plancher strict", floor_rows),
    ):
        directory = output_dir / JUNCTION_COMPARISON_DIR / name
        variant = {**result, "timepoints": rows}
        paths.extend((
            profile_plot(
                variant, directory / profile_name,
                junction_label=label, comparison_limits=limits,
            ),
            plot_baseline_hotspot_estimates(
                variant, directory / ESTIMATE_FIGURE.name,
                junction_label=label, upper_percent=bar_top,
            ),
            plot_central_balance_validation(
                variant, directory / VALIDATION_FIGURE.name, junction_label=label,
            ),
        ))
        if name == "02_plancher_strict":
            control = directory / "controle_plancher_par_jour.txt"
            control.write_text("\n".join(floor_log) + "\n", encoding="utf-8")
            paths.append(control)
    directory = output_dir / JUNCTION_COMPARISON_DIR / "03_profil_continu"
    paths.extend((
        profile_plot(
            result, directory / profile_name, continuous=True,
            junction_label=" — profil continu", comparison_limits=limits,
        ),
        plot_baseline_hotspot_estimates(
            result, directory / ESTIMATE_FIGURE.name, continuous=True,
            junction_label=" — profil continu", upper_percent=bar_top,
        ),
        plot_central_balance_validation(
            result, directory / VALIDATION_FIGURE.name, continuous=True,
            junction_label=" — profil continu",
        ),
    ))
    if pixel_based:
        paths.extend([_write_csv(output_dir / "controle_dtcf_par_fov.csv", controls), *data_paths])
    return paths


def save_outputs(result: Mapping[str, Any], output_dir: Path = OUTPUT_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        _write_csv(output_dir / SUMMARY_CSV.name, result["summary_rows"]),
        _write_csv(output_dir / ROW_CSV.name, result["row_rows"]),
        _write_csv(output_dir / QC_CSV.name, result["qc_rows"]),
        plot_hot_regions_on_planar(
            result, output_dir / PLANAR_HOT_REGION_FIGURE.name
        ),
        plot_hot_zone_percentile_map(
            result, output_dir / PLANAR_HOT_ISODOSE_FIGURE.name
        ),
        _write_csv(
            output_dir / BASELINE_SENSITIVITY_CSV.name,
            hotspot_baseline_sensitivity_rows(result),
        ),
        plot_hotspot_dtcf_vs_non_hot_baseline(
            result, output_dir / BASELINE_SENSITIVITY_FIGURE.name
        ),
        *save_junction_comparison(result, output_dir),
        write_report(result, output_dir / REPORT_PATH.name),
    ]


def save_pixel_outputs(result: Mapping[str, Any], output_dir: Path) -> list[Path]:
    quantile = float(result["hotspot_quantile"])
    pixels = {
        **result,
        "pixel_based": True,
        "timepoints": [as_pixel_timepoint(row, hotspot_quantile=quantile)
                       for row in result["timepoints"]],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report = output_dir / REPORT_PATH.name
    report.write_text(
        "Même analyse que la branche ligne, avec un facteur par pixel.\n"
        f"Région chaude : les {100 * (1 - quantile):g} % de pixels les plus intenses "
        "sur tout le planaire, parmi les pixels du large spectre ≥ 1 % du maximum.\n"
        "Le score continu utilise les quantiles 25–90 % de ce support.\n"
        "Les pixels chauds connectés par leurs 8 voisins forment une région; "
        "son pic guide la jonction dans les chevauchements.\n"
        "Un FOV Siemens à 1,000 impose un facteur 1 sur sa couverture, même en "
        "chevauchement : une moyenne à 1 serait incompatible avec une hausse locale.\n"
        "Même contraste initial que la branche ligne, recalibré sur les comptes "
        "primaires TEW : chaque moyenne pondérée par FOV retrouve la cible Siemens.\n"
        "Les cartes couleur partagent la même échelle dans un cycle, tous jours et "
        "toutes méthodes confondus. Les pointillés marquent les limites des FOV.\n"
        "Le gris indique l'image de fond, hors FOV ou sous 1 % du maximum du large "
        "spectre (masquage visuel seulement); hors FOV, aucun facteur n'est attribué.\n"
        "Les fichiers NPZ conservent les facteurs (pas les pourcentages).\n"
        "Redistribution exploratoire, pas une mesure indépendante du temps "
        "mort local ni une application de l'équation globale à chaque pixel.\n",
        encoding="utf-8",
    )
    return [
        plot_hot_zone_percentile_map(
            pixels, output_dir / PLANAR_HOT_REGION_FIGURE.name, pixel_mask_only=True,
        ),
        plot_hot_zone_percentile_map(pixels, output_dir / PLANAR_HOT_ISODOSE_FIGURE.name),
        _write_csv(output_dir / QC_CSV.name, result["qc_rows"]),
        _write_csv(output_dir / BASELINE_SENSITIVITY_CSV.name,
                   hotspot_baseline_sensitivity_rows(pixels)),
        plot_hotspot_dtcf_vs_non_hot_baseline(
            pixels, output_dir / BASELINE_SENSITIVITY_FIGURE.name,
        ),
        *save_junction_comparison(pixels, output_dir),
        report,
    ]


def run_cycle(
    planar_dir: Path,
    qspect_dir: Path,
    patient_id: str,
    cycle_id: str,
    *,
    metadata_path: Path | None = fov_mapping.DEFAULT_DTCF_METADATA_PATH,
    smoothing_sigma_rows: float = 3.0,
    hotspot_quantile: float = 0.90,
) -> dict[str, Any]:
    result = analyze_cycle(
        planar_dir,
        qspect_dir,
        patient_id,
        cycle_id,
        metadata_path=metadata_path,
        smoothing_sigma_rows=smoothing_sigma_rows,
        hotspot_quantile=hotspot_quantile,
    )
    output_dir = figure_layout.patient_cycle_dir(__file__, patient_id, cycle_id)
    paths = save_outputs(result, output_dir)
    paths += save_pixel_outputs(
        result, figure_layout.patient_cycle_dir(__file__, patient_id, cycle_id, representation="pixel"),
    )
    print(f"DTCF two-zone hotspot: {patient_id}/{cycle_id}")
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
    parser.add_argument("--hotspot-quantile", type=float, default=0.90)
    args = parser.parse_args()
    run_cycle(
        args.planar_dir or planar_processing.default_planar_study_dir(),
        args.qspect_dir or qspect_processing.default_qspect_dir(),
        args.patient,
        args.cycle,
        metadata_path=args.metadata,
        smoothing_sigma_rows=args.sigma_rows,
        hotspot_quantile=args.hotspot_quantile,
    )


if __name__ == "__main__":
    main()
