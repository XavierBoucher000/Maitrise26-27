from pathlib import Path

from core.project_paths import PROJECT_ROOT
import csv
import os
import sys
from typing import Any, Dict, Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


from core import figure_layout
from corrections.dead_time import dead_time
from core import dicom_loader
from core import planar_processing
from core import study_layout


ROOT = PROJECT_ROOT
OUT_DIR = figure_layout.patient_cycle_dir(__file__)
OUT_PATH = OUT_DIR / "planar_dead_time_correction_report.txt"
DTCF_FIGURE_PATH = OUT_DIR / "planar_dead_time_dtcf_summary.png"
GLOBAL_OUT_DIR = figure_layout.shared_dir(__file__)
GLOBAL_RATE_FIGURE_PATH = GLOBAL_OUT_DIR / "global_dead_time_count_rates_all_patients.png"
GLOBAL_LOSS_FIGURE_PATH = GLOBAL_OUT_DIR / "global_dead_time_count_loss_all_patients.png"
GLOBAL_RATE_CSV_PATH = GLOBAL_OUT_DIR / "global_dead_time_rates_all_patients.csv"
CALIBRATION_METHOD_FIGURE_PATH = (
    GLOBAL_OUT_DIR / "dead_time_calibration_methods_published.png"
)
PATIENT_FIT_DIR = GLOBAL_OUT_DIR / "patient_timepoint_fit_exploratory"
PATIENT_FIT_CURVES_PATH = PATIENT_FIT_DIR / "01_methodes_A_B_par_cycle.png"
PATIENT_FIT_TAU_PATH = PATIENT_FIT_DIR / "02_tau_ajuste_vs_publie.png"
PATIENT_FIT_CSV_PATH = PATIENT_FIT_DIR / "ajustements_par_cycle.csv"
MASTER_TABLE_PATH = (
    ROOT
    / "fig"
    / "models"
    / "patient_sensitivity_generalized"
    / "shared"
    / "analysis_master_table.csv"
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
DEFAULT_CYCLE_COLOR = "#777777"


def fmt(value: Any, digits: int = 2, default: str = "n/a") -> str:
    if value is None:
        return default
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def report_rows(title: str, rows: Iterable[Dict[str, Any]]) -> List[str]:
    lines = [
        title,
        "-" * len(title),
        (
            "day | DTCF global | DTCF AP | DTCF PA | delta global/per-view % | "
            "label | TEW counts before DT | TEW counts after DT | loss % | "
            "RWo AP cps | RWo PA cps | RWo mean cps | duration s | corrected cps | activity MBq"
        ),
    ]
    for row in rows:
        corrected_counts = row.get("tew_corrected_counts")
        duration = row.get("duration_seconds")
        corrected_cps = None if corrected_counts is None or duration in (None, 0) else corrected_counts / duration
        rates_by_view = row.get("wide_spectrum_cps_by_view") or {}
        dtcf_by_view = row.get("dead_time_per_view_dtcf") or {}
        lines.append(
            " | ".join(
                [
                    fmt(row.get("day_offset"), 2),
                    fmt(row.get("dead_time_dtcf"), 4),
                    fmt(dtcf_by_view.get("AP"), 4),
                    fmt(dtcf_by_view.get("PA"), 4),
                    fmt(row.get("dead_time_global_vs_per_view_dtcf_percent"), 3),
                    str(row.get("label", "")),
                    fmt(row.get("tew_corrected_counts_before_dead_time"), 1),
                    fmt(corrected_counts, 1),
                    fmt(row.get("dead_time_loss_percent"), 2),
                    fmt(rates_by_view.get("AP"), 1),
                    fmt(rates_by_view.get("PA"), 1),
                    fmt(row.get("wide_spectrum_cps"), 1),
                    fmt(duration, 1),
                    fmt(corrected_cps, 1),
                    fmt(row.get("planar_activity_mbq"), 1),
                ]
            )
        )
    lines.append("")
    return lines


def plot_dtcf_summary(series: Dict[str, List[Dict[str, Any]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="white")
    markers = ["o", "s", "^"]

    for marker, (label, rows) in zip(markers, series.items()):
        day = [row["day_offset"] for row in rows]
        dtcf = [row.get("dead_time_dtcf", 1.0) for row in rows]
        rwo = [float(row.get("wide_spectrum_cps")) / 1000.0 for row in rows]
        axes[0].plot(day, dtcf, marker=marker, linewidth=2.0, label=label)
        axes[1].scatter(rwo, dtcf, marker=marker, s=42, label=label, zorder=3)

    axes[0].set_xlabel("Jour depuis la première acquisition")
    axes[0].set_ylabel("DTCF")
    axes[0].set_title("Facteur de correction du temps mort")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    maximum_rate = planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS
    curve_rates = np.linspace(0.0, maximum_rate, 500)
    curve_dtcf = [
        dead_time.dead_time_correction_factor(
            rate,
            planar_processing.DEAD_TIME_TAU_US,
            max_calibrated_rwo_cps=maximum_rate,
        )[0]
        for rate in curve_rates
    ]
    axes[1].plot(
        curve_rates / 1000.0,
        curve_dtcf,
        color="#333333",
        linewidth=1.8,
        label=f"Modèle paralysable, τ={planar_processing.DEAD_TIME_TAU_US:.3f} µs",
        zorder=2,
    )
    axes[1].axvline(
        maximum_rate / 1000.0,
        color="#C41230",
        linestyle="--",
        linewidth=1.2,
        label="Limite expérimentale ~355 kcps",
    )
    axes[1].set_xlabel("Taux large spectre moyen $R_{Wo}$ (kcps/détecteur)")
    axes[1].set_ylabel("DTCF")
    axes[1].set_title("Courbe du facteur de correction")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    for ax in axes:
        ax.legend(frameon=False, fontsize=9)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    fig.tight_layout()
    DTCF_FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(DTCF_FIGURE_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_published_calibration_methods(rows: List[Dict[str, Any]]) -> None:
    """Recreate the published Method A/B curves and locate our patient rates.

    The original phantom calibration observations are not available locally.
    Consequently, the curves are evaluated from the parameter estimates reported
    by Frezza et al.; they are not refitted to patient data.
    """
    method_a_cf = 9.38
    method_a_tau_us = 0.557
    method_b_cf = 9.36
    method_b_tau_us = 0.550
    current_4w_cf = planar_processing.CAMERA_SENSITIVITY_CPS_PER_MBQ
    current_4w_tau_us = planar_processing.DEAD_TIME_TAU_US

    figure, axes = plt.subplots(
        1, 3, figsize=(20.0, 6.8), facecolor="white", layout="constrained"
    )

    activity = np.linspace(0.0, 500.0, 300)
    axes[0].plot(
        activity,
        method_a_cf * activity / 1000.0,
        color="#1F77B4",
        linewidth=2.8,
        label=f"CF = {method_a_cf:.2f} cps/MBq",
    )
    axes[0].set_xlabel("Activité basse (MBq)", fontsize=14)
    axes[0].set_ylabel("Taux primaire observé (kcps)", fontsize=14)
    axes[0].set_title("Méthode A — étape 1", fontsize=18, fontweight="bold")
    axes[0].text(
        0.05,
        0.84,
        "Ajustement linéaire\nforcé par l’origine",
        transform=axes[0].transAxes,
        fontsize=13,
    )
    axes[0].legend(frameon=False, fontsize=12)

    xw = np.linspace(0.0, 60000.0, 600)
    method_a_rate = dead_time.wide_spectrum_response(
        xw, method_a_cf, method_a_tau_us
    )
    method_b_rate = dead_time.wide_spectrum_response(
        xw, method_b_cf, method_b_tau_us
    )
    axes[1].plot(
        xw / 1000.0,
        method_a_rate / 1000.0,
        color="#1F77B4",
        linewidth=2.8,
        label=(
            f"Méthode A : CF fixé à {method_a_cf:.2f}, "
            f"τ ajusté = {method_a_tau_us:.3f} µs"
        ),
    )
    axes[1].plot(
        xw / 1000.0,
        method_b_rate / 1000.0,
        color="#D62728",
        linewidth=2.3,
        linestyle="--",
        label=(
            f"Méthode B : CF = {method_b_cf:.2f}, "
            f"τ = {method_b_tau_us:.3f} µs"
        ),
    )
    axes[1].set_xlabel("XW = A × RWo / RPo (10³ MBq)", fontsize=14)
    axes[1].set_ylabel("RWo prédit (kcps/détecteur)", fontsize=14)
    axes[1].set_title("Même équation — deux ajustements", fontsize=18, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=11, loc="upper left")

    maximum_patient_rate = max(
        [float(row["rwo_mean_cps"]) for row in rows] or [50000.0]
    )
    curve_limit = max(50000.0, 1.15 * maximum_patient_rate)
    observed_rates = np.linspace(0.0, curve_limit, 500)
    dtcf_values = [
        dead_time.dead_time_correction_factor(
            rate,
            current_4w_tau_us,
            max_calibrated_rwo_cps=(
                planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS
            ),
        )[0]
        for rate in observed_rates
    ]
    axes[2].plot(
        observed_rates / 1000.0,
        dtcf_values,
        color="#333333",
        linewidth=2.8,
        label=(
            f"4W utilisé : CF = {current_4w_cf:.2f}, "
            f"τ = {current_4w_tau_us:.3f} µs"
        ),
    )
    for row in rows:
        color = CYCLE_COLORS.get(
            (str(row["patient"]), str(row["cycle"])), DEFAULT_CYCLE_COLOR
        )
        axes[2].scatter(
            float(row["rwo_mean_cps"]) / 1000.0,
            float(row["dtcf"]),
            color=color,
            s=48,
            edgecolor="black",
            linewidth=0.4,
            zorder=3,
        )
    axes[2].set_xlabel("RWo planaire observé (kcps/détecteur)", fontsize=14)
    axes[2].set_ylabel("DTCF", fontsize=14)
    axes[2].set_title("Application à nos acquisitions", fontsize=18, fontweight="bold")
    axes[2].legend(frameon=False, fontsize=11, loc="upper left")

    for axis in axes:
        axis.tick_params(labelsize=12)
        axis.grid(alpha=0.25, linestyle="--")
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        "Calibration du temps mort selon les méthodes A et B",
        fontsize=23,
        fontweight="bold",
    )
    figure.text(
        0.5,
        -0.015,
        (
            "Courbes reconstruites avec les paramètres publiés; les mesures "
            "phantôme originales ne sont pas disponibles pour un nouvel ajustement."
        ),
        ha="center",
        fontsize=12,
        color="#555555",
    )
    CALIBRATION_METHOD_FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        CALIBRATION_METHOD_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def _read_master_table() -> List[Dict[str, str]]:
    if not MASTER_TABLE_PATH.exists():
        raise FileNotFoundError(
            "The exploratory patient fit requires the generalized analysis "
            f"table: {MASTER_TABLE_PATH}"
        )
    with MASTER_TABLE_PATH.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def fit_patient_timepoints_exploratory() -> List[Dict[str, Any]]:
    """Apply Frezza Methods A/B to patient timepoints as a diagnostic only.

    This deliberately does not claim a camera calibration.  Q/SPECT crop
    activity is used as A, crop primary counts as RPo, and the full-detector
    broad-spectrum rate as RWo.  AP and PA are averaged to keep one simple fit
    per patient-cycle.  The changing activity distribution and attenuation
    violate the controlled-phantom assumptions of the published calibration.
    """
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for row in _read_master_table():
        grouped.setdefault(str(row["dataset_key"]), []).append(row)

    results: List[Dict[str, Any]] = []
    for dataset_key, group in grouped.items():
        group.sort(key=lambda row: float(row["planar_day"]))
        activity = np.asarray(
            [float(row["qspect_activity_at_planar_time_mbq"]) for row in group]
        )
        duration = np.asarray(
            [float(row["actual_frame_duration_s"]) for row in group]
        )
        rpo = np.asarray(
            [
                (
                    float(row["counts_crop_primary_tew_ap_counts"])
                    + float(row["counts_crop_primary_tew_pa_counts"])
                )
                / 2.0
                for row in group
            ]
        ) / duration
        rwo = np.asarray(
            [
                (
                    float(row["wide_spectrum_ap_cps"])
                    + float(row["wide_spectrum_pa_cps"])
                )
                / 2.0
                for row in group
            ]
        )
        low_rate_mask = rwo < 20000.0
        if int(low_rate_mask.sum()) < 2:
            low_rate_mask = np.zeros(rwo.size, dtype=bool)
            low_rate_mask[np.argsort(rwo)[:2]] = True

        fit_a = dead_time.fit_dead_time_method_a(
            activity, rpo, rwo, low_rate_mask
        )
        fit_b = dead_time.fit_dead_time_method_b(activity, rpo, rwo)
        xw = activity * rwo / rpo
        first = group[0]
        results.append(
            {
                "dataset_key": dataset_key,
                "patient": str(first["patient_id"]),
                "cycle": str(first["cycle_id"]),
                "dataset_label": (
                    f"{str(first['patient_id']).upper()} — "
                    f"{MONTH_NAMES_FR.get(str(first['cycle_id'])[5:7], str(first['cycle_id'])[5:7])}"
                ),
                "number_of_timepoints": len(group),
                "timepoints": [str(row["timepoint"]) for row in group],
                "activity_mbq": activity,
                "rpo_cps": rpo,
                "rwo_cps": rwo,
                "xw_mbq": xw,
                "low_rate_mask": low_rate_mask,
                "fit_a": fit_a,
                "fit_b": fit_b,
            }
        )
    results.sort(
        key=lambda row: figure_layout.patient_cycle_sort_key(
            str(row["patient"]), str(row["cycle"])
        )
    )
    return results


def plot_patient_timepoint_fits(results: List[Dict[str, Any]]) -> None:
    """Plot the two article fitting methods for every patient-cycle."""
    figure, axes = plt.subplots(
        2, 3, figsize=(18.0, 10.5), facecolor="white", layout="constrained"
    )
    for axis, result in zip(axes.flat, results):
        xw = np.asarray(result["xw_mbq"], dtype=float)
        rwo = np.asarray(result["rwo_cps"], dtype=float)
        order = np.argsort(xw)
        x_line = np.linspace(0.0, 1.05 * float(np.max(xw)), 400)
        fit_a = result["fit_a"]
        fit_b = result["fit_b"]
        color = CYCLE_COLORS.get(
            (str(result["patient"]), str(result["cycle"])),
            DEFAULT_CYCLE_COLOR,
        )
        axis.scatter(
            xw / 1000.0,
            rwo / 1000.0,
            s=70,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            zorder=4,
            label="Timepoints patients",
        )
        for index in order:
            axis.annotate(
                str(result["timepoints"][index]),
                (xw[index] / 1000.0, rwo[index] / 1000.0),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=10,
            )
        axis.plot(
            x_line / 1000.0,
            dead_time.wide_spectrum_response(
                x_line,
                fit_a.calibration_factor_cps_per_mbq,
                fit_a.tau_us,
            )
            / 1000.0,
            color="#1F77B4",
            linewidth=2.3,
            label=f"Méthode A : τ={fit_a.tau_us:.3f} µs",
        )
        axis.plot(
            x_line / 1000.0,
            dead_time.wide_spectrum_response(
                x_line,
                fit_b.calibration_factor_cps_per_mbq,
                fit_b.tau_us,
            )
            / 1000.0,
            color="#D62728",
            linewidth=2.0,
            linestyle="--",
            label=f"Méthode B : τ={fit_b.tau_us:.3f} µs",
        )
        axis.set_title(str(result["dataset_label"]), fontsize=16, fontweight="bold")
        axis.set_xlabel("XW = A × RWo / RPo (10³ MBq)", fontsize=12)
        axis.set_ylabel("RWo observé (kcps/détecteur)", fontsize=12)
        axis.tick_params(labelsize=11)
        axis.grid(alpha=0.25, linestyle="--")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=9, loc="upper left")
    if len(results) < len(axes.flat):
        summary_axis = axes.flat[-1]
        summary_axis.axis("off")
        summary_axis.text(
            0.05,
            0.85,
            (
                "Test exploratoire\n\n"
                "A = activité du crop Q/SPECT\n"
                "RPo = comptes primaires du crop\n"
                "RWo = taux large spectre global\n\n"
                "Les patients ne remplacent pas\n"
                "une calibration sur fantôme."
            ),
            transform=summary_axis.transAxes,
            fontsize=15,
            va="top",
        )
    figure.suptitle(
        "Ajustement du modèle de temps mort avec les timepoints patients",
        fontsize=22,
        fontweight="bold",
    )
    PATIENT_FIT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        PATIENT_FIT_CURVES_PATH,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def plot_patient_tau_summary(results: List[Dict[str, Any]]) -> None:
    """Compare patient-derived tau estimates with the published 4W value."""
    labels = [str(result["dataset_label"]) for result in results]
    positions = np.arange(len(results), dtype=float)
    figure, axis = plt.subplots(
        figsize=(12.5, 6.5), facecolor="white", layout="constrained"
    )
    for offset, method_name, color, marker in (
        (-0.10, "fit_a", "#1F77B4", "o"),
        (0.10, "fit_b", "#D62728", "s"),
    ):
        fits = [result[method_name] for result in results]
        axis.errorbar(
            positions + offset,
            [fit.tau_us for fit in fits],
            yerr=[fit.tau_standard_error_us for fit in fits],
            fmt=marker,
            markersize=8,
            capsize=4,
            linewidth=1.5,
            color=color,
            label="Méthode A" if method_name == "fit_a" else "Méthode B",
        )
    axis.axhline(
        planar_processing.DEAD_TIME_TAU_US,
        color="#222222",
        linestyle="--",
        linewidth=2.0,
        label=f"Valeur publiée 4W : {planar_processing.DEAD_TIME_TAU_US:.3f} µs",
    )
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylabel("τ ajusté ± erreur standard (µs)", fontsize=15)
    axis.set_title(
        "Les timepoints patients n’identifient pas précisément le temps mort",
        fontsize=20,
        fontweight="bold",
    )
    axis.tick_params(labelsize=12)
    axis.grid(axis="y", alpha=0.25, linestyle="--")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=11)
    PATIENT_FIT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        PATIENT_FIT_TAU_PATH,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def write_patient_fit_csv(results: List[Dict[str, Any]]) -> None:
    PATIENT_FIT_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset_key",
        "patient",
        "cycle",
        "dataset_label",
        "number_of_timepoints",
        "method",
        "calibration_factor_cps_per_mbq",
        "calibration_factor_standard_error",
        "tau_us",
        "tau_standard_error_us",
        "published_tau_4w_us",
    ]
    with PATIENT_FIT_CSV_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for fit in (result["fit_a"], result["fit_b"]):
                writer.writerow(
                    {
                        "dataset_key": result["dataset_key"],
                        "patient": result["patient"],
                        "cycle": result["cycle"],
                        "dataset_label": result["dataset_label"],
                        "number_of_timepoints": result["number_of_timepoints"],
                        "method": fit.method,
                        "calibration_factor_cps_per_mbq": (
                            fit.calibration_factor_cps_per_mbq
                        ),
                        "calibration_factor_standard_error": (
                            fit.calibration_factor_standard_error
                        ),
                        "tau_us": fit.tau_us,
                        "tau_standard_error_us": fit.tau_standard_error_us,
                        "published_tau_4w_us": (
                            planar_processing.DEAD_TIME_TAU_US
                        ),
                    }
                )


def _cycle_display_label(dataset: study_layout.CycleDataset) -> str:
    """Return a concise patient/cycle label for shared figures."""
    year, month = dataset.cycle[:7].split("-")
    return f"{dataset.patient.upper()} — {MONTH_NAMES_FR.get(month, month)} {year}"


def _full_body_dead_time_rows(
    dataset: study_layout.CycleDataset,
) -> List[Dict[str, Any]]:
    """Calculate dead-time monitoring values for genuine whole-body scans.

    Some cycle folders contain an additional short local acquisition with the
    same ``WB RAPIDE`` series description.  The dead-time comparison must use
    comparable whole-body scans, so acquisitions shorter than 80% of the
    longest scan in that cycle are excluded.  For the current Siemens data,
    this retains the 2000-mm scans and rejects the 390-mm P11 July acquisition.
    """
    patient_scans = dicom_loader.load_patient_scans(
        dataset.planar_dir,
        series_description_filter="WB RAPIDE",
    )
    candidates: List[Dict[str, Any]] = []
    for scan in patient_scans["scans"]:
        images = scan.get("images") or []
        if not images:
            continue
        scan_lengths = [
            float(item["scan_length"])
            for item in images
            if item.get("scan_length") not in (None, "")
        ]
        if not scan_lengths:
            continue
        candidates.append(
            {
                "scan": scan,
                "images": images,
                "scan_length_mm": float(np.median(scan_lengths)),
            }
        )
    if not candidates:
        return []

    maximum_scan_length = max(row["scan_length_mm"] for row in candidates)
    minimum_full_body_length = 0.8 * maximum_scan_length
    rows: List[Dict[str, Any]] = []
    for candidate in candidates:
        if candidate["scan_length_mm"] < minimum_full_body_length:
            continue
        images = candidate["images"]
        duration_seconds = planar_processing.acquisition_duration_seconds(images)
        rwo_cps, _counts_by_view, rates_by_view = (
            planar_processing.average_wide_spectrum_rate(images, duration_seconds)
        )
        dtcf, _warnings = dead_time.dead_time_correction_factor(
            rwo_cps,
            planar_processing.DEAD_TIME_TAU_US,
            max_calibrated_rwo_cps=(
                planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS
            ),
        )
        rows.append(
            {
                "patient": dataset.patient,
                "cycle": dataset.cycle,
                "dataset_label": _cycle_display_label(dataset),
                "datetime": dicom_loader.scan_datetime(candidate["scan"]),
                "scan_length_mm": candidate["scan_length_mm"],
                "duration_seconds": duration_seconds,
                "rwo_ap_cps": rates_by_view["AP"],
                "rwo_pa_cps": rates_by_view["PA"],
                "rwo_mean_cps": rwo_cps,
                "dtcf": dtcf,
                "loss_percent": 100.0 * (1.0 - 1.0 / dtcf),
            }
        )

    rows.sort(key=lambda row: (row["datetime"] is None, row["datetime"]))
    first_datetime = next(
        (row["datetime"] for row in rows if row["datetime"] is not None),
        None,
    )
    for index, row in enumerate(rows):
        if first_datetime is not None and row["datetime"] is not None:
            day_offset = (row["datetime"] - first_datetime).total_seconds() / 86400.0
            row["day_offset"] = day_offset
            row["timepoint"] = f"J{int(round(day_offset))}"
        else:
            row["day_offset"] = float(index)
            row["timepoint"] = f"J{index}"
    return rows


def collect_global_dead_time_rows() -> List[Dict[str, Any]]:
    """Collect full-body planar dead-time values from every patient/cycle."""
    groups: List[List[Dict[str, Any]]] = []
    for dataset in study_layout.discover_cycles():
        rows = _full_body_dead_time_rows(dataset)
        if rows:
            groups.append(rows)
    groups.sort(
        key=lambda rows: figure_layout.patient_cycle_sort_key(
            rows[0]["patient"], rows[0]["cycle"]
        )
    )
    return [row for rows in groups for row in rows]


def plot_global_rate_summary(rows: List[Dict[str, Any]]) -> None:
    """Plot rates and count losses as two separate presentation figures."""
    if not rows:
        raise ValueError("No whole-body planar acquisition found")

    groups: List[tuple[str, List[Dict[str, Any]]]] = []
    for row in rows:
        if not groups or groups[-1][0] != row["dataset_label"]:
            groups.append((row["dataset_label"], []))
        groups[-1][1].append(row)

    positions: List[float] = []
    colors: List[str] = []
    timepoint_labels: List[str] = []
    group_centers: List[tuple[float, str]] = []
    separators: List[float] = []
    cursor = 0.0
    for group_index, (label, group_rows) in enumerate(groups):
        group_positions = []
        group_color = CYCLE_COLORS.get(
            (group_rows[0]["patient"], group_rows[0]["cycle"]),
            DEFAULT_CYCLE_COLOR,
        )
        for row in group_rows:
            positions.append(cursor)
            group_positions.append(cursor)
            colors.append(group_color)
            timepoint_labels.append(row["timepoint"])
            cursor += 1.0
        group_centers.append((float(np.mean(group_positions)), label))
        cursor += 0.8
        if group_index < len(groups) - 1:
            separators.append(cursor - 0.4)

    def decorate_axis(ax: plt.Axes) -> None:
        ax.set_xlabel("Timepoint de chaque cycle", fontsize=16, labelpad=48)
        ax.set_xticks(positions, timepoint_labels, fontsize=13)
        ax.tick_params(axis="y", labelsize=13)
        ax.grid(axis="y", linestyle="--", alpha=0.30)
        for center, label in group_centers:
            ax.text(
                center,
                -0.20,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=13,
                weight="bold",
            )
        for separator in separators:
            ax.axvline(separator, color="#B7B7B7", linewidth=1.0, linestyle=":")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    GLOBAL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    rates_kcps = [row["rwo_mean_cps"] / 1000.0 for row in rows]
    rate_fig, rate_ax = plt.subplots(figsize=(15.5, 5.8), facecolor="white")
    rate_ax.bar(positions, rates_kcps, color=colors, width=0.72)
    rate_ax.set_ylabel("Taux moyen 4W $R_{Wo}$ (kcps/détecteur)", fontsize=16)
    rate_ax.set_title(
        "Taux de comptage large spectre avant correction du temps mort",
        fontsize=22,
        weight="bold",
        pad=18,
    )
    for x, value in zip(positions, rates_kcps):
        rate_ax.text(
            x,
            value + max(rates_kcps) * 0.025,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=12,
        )
    decorate_axis(rate_ax)
    rate_fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.25)
    rate_fig.savefig(
        GLOBAL_RATE_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(rate_fig)

    losses = [row["loss_percent"] for row in rows]
    loss_fig, loss_ax = plt.subplots(figsize=(15.5, 5.8), facecolor="white")
    loss_ax.bar(positions, losses, color=colors, width=0.72)
    loss_ax.set_ylabel("Perte de comptes estimée (%)", fontsize=16)
    loss_ax.set_title(
        "Fraction estimée de comptes perdus par temps mort",
        fontsize=22,
        weight="bold",
        pad=18,
    )
    for x, value in zip(positions, losses):
        loss_ax.text(
            x,
            value + max(losses) * 0.035,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=12,
        )
    decorate_axis(loss_ax)
    loss_fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.25)
    loss_fig.savefig(
        GLOBAL_LOSS_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(loss_fig)

    fieldnames = [
        "patient",
        "cycle",
        "timepoint",
        "day_offset",
        "datetime",
        "scan_length_mm",
        "duration_seconds",
        "rwo_ap_cps",
        "rwo_pa_cps",
        "rwo_mean_cps",
        "dtcf",
        "loss_percent",
    ]
    with GLOBAL_RATE_CSV_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_report() -> str:
    cycle_label = os.environ.get("FIG_CYCLE", figure_layout.DEFAULT_CYCLE)
    lines = [
        "Planar Lu-177 Dead-Time Correction Report",
        "==========================================",
        "",
        "Method:",
        "  Scatter correction: TEW on geometric mean AP/PA photopeak.",
        "  Dead-time correction: Frezza/Desy paralyzable model.",
        "  DTCF solves: 1 = DTCF * exp(-DTCF * RWo * tau).",
        "  Corrected primary rate: RPt = DTCF * RPo.",
        "  One global DTCF is applied uniformly to the full planar image.",
        "",
        "Parameters:",
        f"  tau = {planar_processing.DEAD_TIME_TAU_US:g} us for the 4W 55-250 keV scheme",
        f"  camera sensitivity = {planar_processing.CAMERA_SENSITIVITY_CPS_PER_MBQ:g} cps/MBq",
        "  RPo = TEW-corrected photopeak count rate.",
        "  RWo = arithmetic mean of raw AP and PA detector count rates before TEW or GM.",
        f"  Wide-window components used: {', '.join(planar_processing.DEAD_TIME_WIDE_WINDOW_ENERGIES)}",
        f"  Experimentally calibrated range ends near {planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS / 1000:.0f} kcps/detector.",
        "",
        "Interpretation:",
        "  DTCF = multiplicative correction applied to primary counts/images.",
        "  loss % = 100 * (1 - 1/DTCF).",
        "  The correction is spatially global: every pixel receives the same DTCF.",
        "  AP/PA-specific DTCFs are reported only to quantify the approximation made by the global factor.",
        "  activity MBq is only shown when duration and camera sensitivity are available.",
        "",
    ]

    rows_2026 = planar_processing.planar_tew_decay_data(planar_processing.default_planar_study_dir())
    plot_series = {cycle_label.replace("__Studies", ""): rows_2026}
    lines.extend(report_rows(f"Dataset {cycle_label} planar WB", rows_2026))

    plot_dtcf_summary(plot_series)

    lines.extend(
        [
            "Notes:",
            f"  The dead-time correction has a small effect in the {cycle_label} planar data.",
            "  RWo must match the wide-window definition used when tau was calibrated.",
            "  The 0.55 us value in Desy et al. (2022) belongs to the 6W 18-680 keV scheme;",
            "  the present 4W 55-250 keV data require tau = 0.632 us (Frezza et al., 2020, Table 6).",
            "  Method A first fits CF on low-rate data, then fits tau with CF fixed.",
            "  Method B fits CF and tau simultaneously over the full usable range.",
            "  The current patient pipeline applies published 4W parameters; it does not refit them.",
            "  Reference: Desy et al., EJNMMI Physics 2022;9:54, DOI 10.1186/s40658-022-00484-w.",
            "  Calibration: Frezza et al., EJNMMI Physics 2020;7:10, DOI 10.1186/s40658-020-0275-6.",
            "  These planar values are still not fully attenuation-corrected.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(build_report(), encoding="utf-8")
    global_rows = collect_global_dead_time_rows()
    plot_global_rate_summary(global_rows)
    plot_published_calibration_methods(global_rows)
    patient_fit_results = fit_patient_timepoints_exploratory()
    plot_patient_timepoint_fits(patient_fit_results)
    plot_patient_tau_summary(patient_fit_results)
    write_patient_fit_csv(patient_fit_results)
    print(f"Saved: {OUT_PATH}")
    print(f"Saved: {DTCF_FIGURE_PATH}")
    print(f"Saved: {GLOBAL_RATE_FIGURE_PATH}")
    print(f"Saved: {GLOBAL_LOSS_FIGURE_PATH}")
    print(f"Saved: {GLOBAL_RATE_CSV_PATH}")
    print(f"Saved: {CALIBRATION_METHOD_FIGURE_PATH}")
    print(f"Saved: {PATIENT_FIT_CURVES_PATH}")
    print(f"Saved: {PATIENT_FIT_TAU_PATH}")
    print(f"Saved: {PATIENT_FIT_CSV_PATH}")


if __name__ == "__main__":
    main()
