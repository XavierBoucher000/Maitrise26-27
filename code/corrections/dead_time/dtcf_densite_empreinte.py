"""Estimate a planar DTCF from the moving detector footprint, without a Siemens fit."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D

from core import dicom_loader, figure_layout, planar_processing, qspect_processing
from corrections.ct_attenuation import attenuation_correction as ac
from corrections.dead_time import dead_time
from crop_alignment import planar_fov_dtcf_map as fov_mapping


def moving_footprint(
    rows: int, row_mm: float, aperture_mm: float, speed_mm_s: float,
    duration_s: float, *, step_mm: float = 2.0, offset_mm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return axial positions and fractional row coverage for a centered scan."""
    geometry = np.array([rows, row_mm, aperture_mm, speed_mm_s, duration_s, step_mm])
    if not np.all(np.isfinite(geometry)) or np.any(geometry <= 0) or not np.isfinite(offset_mm):
        raise ValueError("Invalid footprint geometry")
    travel = duration_s * speed_mm_s
    n = max(2, int(np.ceil(travel / step_mm)))
    dt = duration_s / n
    midpoint = rows * row_mm / 2.0 + offset_mm
    centers = midpoint - travel / 2.0 + (np.arange(n) + 0.5) * (travel / n)
    edges = np.arange(rows + 1) * row_mm
    overlap = np.minimum(centers[:, None] + aperture_mm / 2, edges[1:]) - np.maximum(
        centers[:, None] - aperture_mm / 2, edges[:-1]
    )
    return centers, np.clip(overlap / row_mm, 0.0, 1.0), dt


def density_and_detector_rate(
    counts: np.ndarray, area_cm2: float, footprint: np.ndarray, dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert counts to cps/cm² using exposure, then integrate back to detector cps."""
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or counts.shape[0] != footprint.shape[1]:
        raise ValueError("Image and footprint must use the same axial rows")
    if not np.isfinite(area_cm2) or area_cm2 <= 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Pixel area and time step must be positive")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("Wide-window counts must be finite and non-negative")
    dwell = footprint.sum(axis=0) * dt
    if np.any(counts[dwell == 0] > 0):
        raise ValueError("Reported counts outside the modeled scan footprint")
    density = np.divide(counts, dwell[:, None] * area_cm2,
                        out=np.zeros_like(counts), where=dwell[:, None] > 0)
    rates = footprint @ (np.sum(density, axis=1) * area_cm2)
    return density, rates, dwell


def exposure_weighted_row_factors(footprint: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Average the correction over the positions at which each row was visible."""
    exposure = footprint.sum(axis=0)
    return np.divide(footprint.T @ factors, exposure,
                     out=np.full(exposure.shape, np.nan), where=exposure > 0)


def _dtcf(rate: float, tau_us: float) -> float:
    return dead_time.dead_time_correction_factor(
        rate, tau_us, max_calibrated_rwo_cps=planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS
    )[0]


def estimate_scan(
    images: list[dict], *, aperture_mm: float, tau_us: float, offset_mm: float = 0.0,
) -> dict[str, Any]:
    """Estimate AP and PA head rates, then correct TEW counts before GM."""
    timing = planar_processing.planar_timing_from_dicom(images, aperture_mm)
    groups = planar_processing.group_ap_pa_by_energy(images)
    wide: dict[str, np.ndarray] = {}
    spacings = []
    for view in ("AP", "PA"):
        frames = []
        for energy in planar_processing.DEAD_TIME_WIDE_WINDOW_ENERGIES:
            frame = groups.get(energy, {}).get(view)
            if frame is None or frame.get("pixel_spacing") is None:
                raise ValueError(f"Missing planar window or spacing: {view}, {energy}")
            spacings.append(np.asarray(frame["pixel_spacing"], dtype=float))
            frames.append(np.asarray(frame["image"], dtype=float))
        wide[view] = np.sum(frames, axis=0)
    if wide["AP"].shape != wide["PA"].shape or not np.allclose(spacings, spacings[0]):
        raise ValueError("Planar frames must have matching shapes and pixel spacing")
    row_mm, column_mm = spacings[0]
    if min(row_mm, column_mm) <= 0 or not np.all(np.isfinite(spacings)):
        raise ValueError("Invalid planar pixel spacing")
    nrows = wide["AP"].shape[0]
    centers, footprint, dt = moving_footprint(
        nrows, row_mm, aperture_mm, timing.scan_velocity_mm_per_s,
        timing.actual_frame_duration_s, offset_mm=offset_mm,
    )
    heads = {}
    for view in ("AP", "PA"):
        density, rates, dwell = density_and_detector_rate(
            wide[view], row_mm * column_mm / 100.0, footprint, dt
        )
        factors = np.array([_dtcf(rate, tau_us) for rate in rates])
        global_rate = float(wide[view].sum() / timing.actual_frame_duration_s)
        heads[view] = {
            "density": density, "rate": rates, "global_rate": global_rate,
            "row_dtcf": exposure_weighted_row_factors(footprint, factors),
            "dwell": dwell, "global_dtcf": _dtcf(global_rate, tau_us),
            "count_closure_error": float(rates.sum() * dt - wide[view].sum()),
        }
    ap, pa = (ac.tew_correct_view_image(groups, view) for view in ("AP", "PA"))
    covered = np.isfinite(heads["AP"]["row_dtcf"]) & np.isfinite(heads["PA"]["row_dtcf"])
    observed = ac.geometric_mean(ap, pa)
    if np.any(observed[~covered] > 0):
        raise ValueError("Primary counts outside the modeled scan footprint")
    corrected = ac.geometric_mean(
        ap * np.where(covered, heads["AP"]["row_dtcf"], 1.0)[:, None],
        pa * np.where(covered, heads["PA"]["row_dtcf"], 1.0)[:, None],
    )
    return {
        "heads": heads, "centers": centers, "rows_mm": (np.arange(nrows) + 0.5) * row_mm,
        "observed": observed, "corrected": corrected, "timing": timing,
        "primary_by_head": {"AP": ap, "PA": pa},
        "pixel_spacing_mm": (row_mm, column_mm),
        "global_factor": np.sqrt(heads["AP"]["global_dtcf"] * heads["PA"]["global_dtcf"]),
    }


def _gain(observed: np.ndarray, corrected: np.ndarray) -> float:
    total = float(observed.sum())
    return 100.0 * (float(corrected.sum()) / total - 1.0) if total > 0 else float("nan")


def analyze_cycle(planar_dir: Path, qspect_dir: Path | None, patient: str, cycle: str,
                  *, aperture_mm: float, tau_us: float, offset_mm: float,
                  wide_image_builder: Callable | None = None,
                  ) -> tuple[list[dict], list[str]]:
    """Compute all planar profiles first; attach Q/SPECT comparisons by date only."""
    scans = [(dicom_loader.scan_datetime(scan), scan) for scan in ac.sorted_planar_scans(planar_dir)]
    valid_dates = [time for time, _ in scans if time is not None]
    if not valid_dates:
        raise ValueError("No dated whole-body planar acquisition")
    start = min(valid_dates)
    duplicates = Counter(time.date() for time in valid_dates)
    results, qc = [], []
    for time, scan in scans:
        if time is None:
            qc.append("Acquisition planaire sans date : ignorée.")
            continue
        label = f"J{round((time - start).total_seconds() / 86400)}"
        try:
            row = estimate_scan(scan["images"], aperture_mm=aperture_mm,
                                tau_us=tau_us, offset_mm=offset_mm)
        except (ValueError, RuntimeError) as error:
            qc.append(f"{label} ({time:%Y-%m-%d}) : {error}")
            continue
        if wide_image_builder is not None:
            try:
                row["wide_spectrum_image"] = wide_image_builder(scan["images"])
            except ValueError as error:
                qc.append(f"{label} ({time:%Y-%m-%d}) : masque chaud indisponible : {error}")
        results.append({**row, "label": label, "date": time.date()})
    if qspect_dir is not None:
        try:
            ref = fov_mapping.analyze_cycle(planar_dir, qspect_dir, patient, cycle)
        except (ValueError, FileNotFoundError) as error:
            qc.append(f"Comparaison Siemens indisponible : {error}")
            ref = {"timepoints": []}
        refs = {r["study_date"]: r for r in ref["timepoints"]}
        for row in results:
            match = refs.get(row["date"].strftime("%Y%m%d"))
            if duplicates[row["date"]] != 1 or match is None:
                qc.append(f"{row['label']} : aucune référence Siemens appariée sans ambiguïté.")
                continue
            row["reference"] = match
    return results, qc


def _save(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def plot_density(row: dict, out: Path) -> None:
    """Show both input density maps on a common scale for the first acquisition."""
    heads = row["heads"]
    ap, pa = heads["AP"]["density"], heads["PA"]["density"]
    pa = np.fliplr(pa) if planar_processing.ALIGN_PA_TO_AP else pa
    positive = np.concatenate((ap[ap > 0], pa[pa > 0]))
    if positive.size == 0:
        return
    row_mm, column_mm = row["pixel_spacing_mm"]
    extent = (0, ap.shape[1] * column_mm / 10, ap.shape[0] * row_mm / 10, 0)
    fig, axs = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(8.4, 6.6),
                            layout="constrained")
    norm = PowerNorm(gamma=0.60, vmin=0, vmax=float(np.percentile(positive, 99.5)))
    for axis, image, view in zip(axs, (ap, pa), ("AP", "PA")):
        handle = axis.imshow(image, extent=extent, cmap="magma", norm=norm, aspect="equal")
        axis.set_title(view, fontsize=16, fontweight="bold")
        axis.set_xlabel("Position transversale (cm)", fontsize=14)
        axis.tick_params(labelsize=12)
    axs[0].set_ylabel("Position axiale (cm)", fontsize=14)
    fig.colorbar(handle, ax=axs, extend="max", pad=0.05).set_label("Densité (cps/cm²)", fontsize=14)
    fig.suptitle(f"Densité du taux large spectre par tête — {row['label']}",
                 fontsize=20, fontweight="bold")
    _save(fig, out / "00_densite_large_spectre_par_tete.png")


def plot_profiles(rows: list[dict], out: Path, *, rates: bool) -> None:
    ncols = min(2, len(rows))
    nrows = (len(rows) + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, sharex=True, sharey=True,
                            figsize=(11.5, 1.2 + 2.45 * nrows), squeeze=False)
    for ax, row in zip(axs.flat, rows):
        for view, color in (("AP", "#0072B2"), ("PA", "#D55E00")):
            head = row["heads"][view]
            x = row["centers"] if rates else row["rows_mm"]
            y = head["rate"] / 1000 if rates else 100 * (head["row_dtcf"] - 1)
            ax.plot(x / 10, y, color=color, linewidth=2, label=view)
            if rates:
                ax.axhline(head["global_rate"] / 1000, color=color, linestyle=":", linewidth=1)
        ax.set_title(row["label"], loc="left", fontsize=16, fontweight="bold")
        ax.tick_params(labelsize=12)
        ax.grid(axis="y", alpha=0.22)
    for ax in list(axs.flat)[len(rows):]:
        ax.set_visible(False)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    if rates:
        handles.append(Line2D([], [], color="#555555", linestyle=":", linewidth=1.3))
        labels.append("Moyenne du balayage")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93),
               ncol=len(labels), frameon=False, fontsize=12)
    fig.suptitle("Taux large spectre vu par chaque tête" if rates else
                 "Correction planaire selon la position", fontsize=21, fontweight="bold")
    fig.supxlabel("Position axiale du centre de la tête (cm)" if rates else
                  "Position axiale dans l’image planaire (cm)", fontsize=15)
    fig.supylabel("Taux (kcps)" if rates else "Correction (%)", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, out / ("01_taux_par_tete.png" if rates else "02_dtcf_par_ligne.png"))


def plot_comparisons(rows: list[dict], out: Path) -> None:
    matched = [row for row in rows if "reference" in row]
    if not matched:
        return
    fig, axs = plt.subplots(1, 3, sharey=True, figsize=(11.0, 4.5))
    x = np.arange(len(matched))
    for i, ax in enumerate(axs):
        targets, predicted = [], []
        for row in matched:
            ref = row["reference"]
            mapped = ref["mapped_fovs"][i]
            region = slice(mapped["row_top"], mapped["row_bottom"])
            targets.append(100 * (ref["dtcf_values"][i] - 1))
            predicted.append(_gain(row["observed"][region], row["corrected"][region]))
        ax.bar(x - 0.18, targets, 0.36, color="#777777", label="Siemens Q/SPECT")
        ax.bar(x + 0.18, predicted, 0.36, color="#6F4C9B", label="Empreinte planaire")
        ax.set_title(f"FOV {i + 1}", fontsize=16, fontweight="bold")
        ax.set_xticks(x, [row["label"] for row in matched], fontsize=12)
        ax.tick_params(labelsize=12)
        ax.grid(axis="y", alpha=0.22)
    axs[0].set_ylabel("Correction moyenne (%)", fontsize=15)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.9),
               ncol=2, frameon=False, fontsize=12)
    fig.suptitle("Correction planaire et référence Siemens par FOV", fontsize=20, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    _save(fig, out / "03_comparaison_siemens_par_fov.png")

    fig, ax = plt.subplots(figsize=(9.4, 5.0))
    values = [[], [], []]
    for row in matched:
        ref = row["reference"]
        crop = slice(ref["crop_top"], ref["crop_bottom"])
        observed = row["observed"][crop]
        values[0].append(100 * (row["global_factor"] - 1))
        values[1].append(_gain(observed, observed * np.asarray(ref["row_factors"])[crop, None]))
        values[2].append(_gain(observed, row["corrected"][crop]))
    for i, (label, color) in enumerate((("Global par tête", "#424242"),
                                         ("Siemens par FOV", "#909090"),
                                         ("Empreinte planaire", "#6F4C9B"))):
        bars = ax.bar(x + (i - 1) * 0.25, values[i], 0.23, color=color, label=label)
        ax.bar_label(bars, labels=[f"{value:.2f}".replace(".", ",") for value in values[i]],
                     fontsize=11, padding=3)
    ax.set_xticks(x, [row["label"] for row in matched], fontsize=12)
    ax.tick_params(labelsize=12)
    ax.set_ylabel("Hausse des comptes primaires (%)", fontsize=15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.margins(y=0.17)
    fig.suptitle("Effet des corrections sur le même crop planaire", fontsize=20, fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.9),
               ncol=3, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    _save(fig, out / "04_gain_comptes_sur_crop_commun.png")


def run_cycle(planar_dir: Path, qspect_dir: Path | None, patient: str, cycle: str,
              *, aperture_mm: float = planar_processing.DETECTOR_LONGITUDINAL_FOV_MM,
              tau_us: float = planar_processing.DEAD_TIME_TAU_US,
              offset_mm: float = 0.0) -> Path:
    rows, qc = analyze_cycle(planar_dir, qspect_dir, patient, cycle, aperture_mm=aperture_mm,
                             tau_us=tau_us, offset_mm=offset_mm)
    out = figure_layout.patient_cycle_dir(__file__, patient, cycle)
    out.mkdir(parents=True, exist_ok=True)
    report = [
        "Prototype sans ajustement sur Siemens. Entrée : comptes planaires bruts AP/PA des quatre fenêtres.",
        f"Empreinte rectangulaire longitudinale : {aperture_mm:g} mm (hypothèse du pipeline). Tau : {tau_us:g} µs.",
        f"Trajet centré sur la matrice avec décalage {offset_mm:g} mm, vitesse DICOM constante; durée effectivement enregistrée supposée en mouvement.",
        "La densité de taux observé est estimée par comptes / exposition intégrée de la ligne / aire du pixel.",
        "La somme pondérée par l'aire couverte reconstitue le taux par tête. Les facteurs sont moyennés par exposition,",
        "puis appliqués aux images TEW AP/PA avant la moyenne géométrique. Les pointillés de la figure 01 sont les taux globaux par tête.",
        "Les comptes sont supposés se répartir uniformément pendant l'exposition d'une ligne à taux observé constant.",
        "L'image ne contient pas le débit instantané ni les coordonnées du trajet. La conservation des comptes est un contrôle algébrique,",
        "pas une validation du taux local. Les références Siemens viennent du Q/SPECT : géométrie et temps d'acquisition distincts.",
        "J0 = première acquisition planaire datée; les étiquettes ne donnent pas le temps après injection.",
        "",
    ]
    for row in rows:
        t = row["timing"]
        report.append(f"{row['label']} — {row['date']} : durée {t.actual_frame_duration_s:.2f} s, "
                      f"vitesse {t.scan_velocity_mm_per_s:g} mm/s, nominal {t.scan_length_mm:g} mm; "
                      f"gain sur l'image complète {_gain(row['observed'], row['corrected']):.3f} %.")
        for view, head in row["heads"].items():
            report.append(f"  {view} : global {head['global_rate']/1000:.3f} kcps; "
                          f"pic {head['rate'].max()/1000:.3f} kcps; "
                          f"exposition maximale {head['dwell'].max():.2f} s; "
                          f"écart de fermeture {head['count_closure_error']:.3g} comptes.")
    if qc:
        report.extend(["", "Contrôle des acquisitions", *qc])
    (out / "methodologie_et_controles.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    if not rows:
        raise ValueError(f"Aucune acquisition analysable; voir {out / 'methodologie_et_controles.txt'}")
    plot_density(rows[0], out)
    plot_profiles(rows, out, rates=True)
    plot_profiles(rows, out, rates=False)
    plot_comparisons(rows, out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default=os.environ.get("FIG_PATIENT", figure_layout.DEFAULT_PATIENT))
    parser.add_argument("--cycle", default=os.environ.get("FIG_CYCLE", figure_layout.DEFAULT_CYCLE))
    parser.add_argument("--planar-dir", type=Path)
    parser.add_argument("--qspect-dir", type=Path)
    parser.add_argument("--planar-only", action="store_true")
    parser.add_argument("--aperture-mm", type=float, default=planar_processing.DETECTOR_LONGITUDINAL_FOV_MM)
    parser.add_argument("--tau-us", type=float, default=planar_processing.DEAD_TIME_TAU_US)
    parser.add_argument("--offset-mm", type=float, default=0.0)
    args = parser.parse_args()
    print(run_cycle(args.planar_dir or planar_processing.default_planar_study_dir(),
                    None if args.planar_only else (args.qspect_dir or qspect_processing.default_qspect_dir()),
                    args.patient, args.cycle, aperture_mm=args.aperture_mm,
                    tau_us=args.tau_us, offset_mm=args.offset_mm))


if __name__ == "__main__":
    main()
