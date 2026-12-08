"""Tester une influence gaussienne des rangées visibles sur la correction locale."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import lambertw

from core import dicom_loader, figure_layout, planar_processing, qspect_processing, study_layout
from corrections.dead_time import dead_time, dtcf_densite_empreinte as line
from corrections.dead_time.generate_planar_dead_time_report import CYCLE_COLORS, MONTH_NAMES_FR
from crop_alignment import planar_qspect_profile_crop

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import PowerNorm


DEFAULT_SIGMAS_CM = (5.0, 10.0, 20.0)
COLORS = ("#0072B2", "#D55E00", "#009E73")


def gaussian_weights(distance: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * np.square(distance / sigma))


def effective_rates(
    visible_rates: np.ndarray, row_mm: float, sigma_mm: float,
) -> np.ndarray:
    """Compute R_t * sum_j(p_tj * G_ij) for each target row i at each time t."""
    visible_rates = np.asarray(visible_rates, dtype=float)
    if visible_rates.ndim != 2 or not visible_rates.size:
        raise ValueError("Expected a nonempty time by row matrix")
    if np.any(~np.isfinite(visible_rates)) or np.any(visible_rates < 0):
        raise ValueError("Visible rates must be finite and non-negative")
    if not np.isfinite(row_mm) or row_mm <= 0 or np.isnan(sigma_mm) or sigma_mm <= 0:
        raise ValueError("Row spacing and Gaussian sigma must be positive")
    total = visible_rates.sum(axis=1, keepdims=True)
    if np.isinf(sigma_mm):
        return np.broadcast_to(total, visible_rates.shape)
    # p_tj = visible_rates[t, j] / total[t]. Multiplying the weighted
    # probability by total[t] cancels this denominator, with zero rate -> zero.
    nrows = visible_rates.shape[1]
    distances = np.arange(1 - nrows, nrows) * row_mm
    kernel = gaussian_weights(distances, sigma_mm)
    weighted = fftconvolve(visible_rates, kernel[None, :], mode="same", axes=1)
    # Only removes numerical roundoff, not physical rates.
    return np.clip(weighted, 0, total)


def _correction_factors(rates: np.ndarray, tau_us: float) -> np.ndarray:
    """Vectorized evaluation of the same principal Lambert W inverse as Frezza."""
    if not np.isfinite(tau_us) or tau_us <= 0:
        raise ValueError("Tau must be positive and finite")
    limit = planar_processing.DEAD_TIME_MAX_CALIBRATED_RWO_CPS
    if np.any(~np.isfinite(rates)) or np.any(rates < 0) or np.any(rates > limit):
        raise ValueError("Effective rates are outside the calibrated count-rate range")
    a = rates * tau_us * 1e-6
    if np.any(a >= dead_time.PARALYZABLE_DOMAIN_LIMIT):
        raise ValueError("Effective rates are outside the paralyzable-model domain")
    active = a >= dead_time.SMALL_A_THRESHOLD
    factors = np.ones_like(a)
    factors[active] = -lambertw(-a[active], k=0).real / a[active]
    return factors


def gaussian_row_factors(
    row_rates: np.ndarray, footprint: np.ndarray, row_mm: float, sigma_mm: float, tau_us: float,
) -> np.ndarray:
    """Average the position-specific DTCF only over the target row's exposure."""
    rates = effective_rates(footprint * row_rates[None, :], row_mm, sigma_mm)
    valid = footprint > 0
    weighted_factors = _correction_factors(rates[valid], tau_us) * footprint[valid]
    integrated = np.zeros(footprint.shape)
    integrated[valid] = weighted_factors
    exposure = footprint.sum(axis=0)
    return np.divide(integrated.sum(axis=0), exposure, out=np.full(exposure.shape, np.nan),
                     where=exposure > 0)


def integrated_row_rates(row: dict, view: str) -> np.ndarray:
    """Convert wide-spectrum cps/cm² back to unoccluded row cps."""
    row_mm, col_mm = row["pixel_spacing_mm"]
    return row["heads"][view]["density"].sum(axis=1) * (row_mm * col_mm / 100.0)


def corrected_gm(row: dict, factors: dict[str, np.ndarray]) -> np.ndarray:
    images = {}
    for view, primary in row["primary_by_head"].items():
        images[view] = primary * np.where(np.isfinite(factors[view]), factors[view], 1.0)[:, None]
    return line.ac.geometric_mean(images["AP"], images["PA"])


def plot_weights(row: dict, footprint: np.ndarray, sigmas_cm: tuple[float, ...], out: Path) -> None:
    """Show p and p*G at the peak AP head rate, centered on the hottest visible row."""
    t = int(np.argmax(row["heads"]["AP"]["rate"]))
    visible = footprint[t] > 0
    rate = footprint[t] * integrated_row_rates(row, "AP")
    if rate.sum() <= 0:
        return
    target = int(np.argmax(rate))
    distance = (row["rows_mm"][visible] - row["rows_mm"][target]) / 10
    probability = rate[visible] / rate.sum()
    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    ax.plot(distance, 100 * probability, color="#343434", linewidth=2.2,
            label="Part du taux visible")
    for sigma, color in zip(sigmas_cm, COLORS):
        weight = gaussian_weights(distance, sigma)
        ax.plot(distance, 100 * probability * weight, color=color, linewidth=1.8,
                label=f"Pondérée, σ = {sigma:g} cm")
    ax.axvline(0, color="#666666", linewidth=1, linestyle=":")
    ax.set(xlabel="Distance à la rangée cible (cm)", ylabel="Part du taux de la tête AP (%)")
    ax.xaxis.label.set_size(15)
    ax.yaxis.label.set_size(15)
    fig.suptitle(f"Contribution des rangées visibles, {row['label']}",
                 fontsize=21, fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=11, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 0.91))
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=12)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    line._save(fig, out)


def plot_sigma_on_patient(row: dict, footprint: np.ndarray, aperture_mm: float,
                          sigmas_cm: tuple[float, ...], patient: str, out: Path) -> None:
    """Draw Gaussian distances on AP at one position, not an effective DTCF map."""
    head = row["heads"]["AP"]
    if not np.any(head["density"] > 0):
        return
    t = int(np.argmax(head["rate"]))
    z_cm = row["rows_mm"] / 10.0
    row_mm, col_mm = row["pixel_spacing_mm"]
    center_cm = row["centers"][t] / 10.0
    target_cm = z_cm[np.argmin(abs(z_cm - center_cm))]
    start_cm, end_cm = center_cm - aperture_mm / 20.0, center_cm + aperture_mm / 20.0
    margin = 6.0
    top = max(0, min(start_cm, target_cm - max(sigmas_cm)) - margin)
    ny, nx = head["density"].shape
    bottom = min(ny * row_mm / 10.0, max(end_cm, target_cm + max(sigmas_cm)) + margin)
    wide_cm = nx * col_mm / 10.0
    pixel_area = (0, wide_cm, ny * row_mm / 10.0, 0)
    mask = (z_cm >= top) & (z_cm <= bottom)
    values = head["density"][mask]
    positive = values[values > 0]
    if positive.size == 0:
        return
    vmax = np.percentile(positive, 98.0)
    fig, axes = plt.subplots(1, len(sigmas_cm), figsize=(3.5 * len(sigmas_cm) + 1.2, 5.8),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes.ravel()
    target_color = "#D55E00"
    detector_color = "#333333"
    sigma_color = "#0072B2"
    for ax, sigma in zip(axes, sigmas_cm):
        ax.imshow(head["density"], cmap="gray_r", vmin=0, vmax=vmax, extent=pixel_area,
                  interpolation="nearest")
        weight = gaussian_weights(z_cm - target_cm, sigma)
        weight = np.where(footprint[t] > 0, weight, np.nan)
        # Separate ribbon: G only, not counts p, their product p*G, or a DTCF.
        ribbon = ax.imshow(weight[:, None], cmap="Blues", vmin=0, vmax=1, interpolation="nearest",
                           extent=(wide_cm + 1.1, wide_cm + 5.6, pixel_area[2], 0))
        for edge in (start_cm, end_cm):
            ax.axhline(edge, color=detector_color, linewidth=1.4, linestyle=(0, (2, 2)), zorder=4)
        for edge in (target_cm - sigma, target_cm + sigma):
            ax.hlines(edge, 0, wide_cm, linewidth=1.55, color=sigma_color,
                      linestyle=(0, (5, 3)), zorder=5)
        ax.hlines(target_cm, 0, wide_cm + 5.6, color=target_color, linewidth=1.8, zorder=6)
        ax.set(xlim=(0, wide_cm + 5.7), ylim=(bottom, top))
        ax.set_title(f"σ = {sigma:g} cm", fontsize=17, fontweight="bold")
        ax.set_xlabel("Position transversale (cm)", fontsize=14)
        ax.tick_params(labelsize=12)
    axes[0].set_ylabel("Position axiale (cm)", fontsize=14)
    fig.subplots_adjust(left=0.085, right=0.885, top=0.75, bottom=0.14, wspace=0.10)
    bar_ax = fig.add_axes([0.90, 0.25, 0.019, 0.40])
    bar = fig.colorbar(ribbon, cax=bar_ax, ticks=[0, 0.5, 1])
    bar.set_ticklabels(["0", "0,5", "1"])
    bar.ax.tick_params(labelsize=12)
    bar.set_label("Poids gaussien (0 à 1)", fontsize=14)
    handles = [
        Line2D([], [], color=target_color, lw=1.8, label="Rangée cible"),
        Line2D([], [], color=detector_color, lw=1.4, linestyle=(0, (2, 2)),
               label="Limites du détecteur"),
        Line2D([], [], color=sigma_color, lw=1.55, linestyle=(0, (5, 3)),
               label="Distance ±σ (poids ≈ 61 %)"),
    ]
    fig.suptitle(f"Portée de la gaussienne sur le planaire AP, {patient.upper()} {row['label']}",
                 fontsize=21, fontweight="bold")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=3,
               frameon=False, fontsize=12)
    line._save(fig, out)


def sigma_coverage_bands(sigmas_cm: tuple[float, ...], lo: float, hi: float
                         ) -> list[tuple[float, float, list[tuple[float, float]]]]:
    """Give each new ±sigma band, clipped to detector bounds relative to the target."""
    bands = []
    previous = 0.0
    for sigma in sigmas_cm:
        spans = [(max(lo, a), min(hi, b)) for a, b in ((-sigma, -previous), (previous, sigma))]
        spans = [(a, b) for a, b in spans if a < b]
        width = max(0.0, min(sigma, hi) - max(-sigma, lo))
        bands.append((sigma, width, spans))
        previous = sigma
    return bands


def plot_central_sigma_coverage(row: dict, aperture_mm: float, sigmas_cm: tuple[float, ...],
                                patient: str, out: Path, *,
                                crop_bounds: tuple[int, int] | None = None) -> None:
    """Center the bands on the middle of the sweep or on a row of the supplied crop."""
    density = row["heads"]["AP"]["density"]
    row_mm, col_mm = row["pixel_spacing_mm"]
    z_cm = row["rows_mm"] / 10
    first, last = (0, density.shape[0]) if crop_bounds is None else crop_bounds
    if not 0 <= first < last <= density.shape[0]:
        raise ValueError("Les limites du crop sont hors de l’image planaire.")
    if crop_bounds is None:
        centers = row["centers"]
        center = float((centers[0] + centers[-1]) / 20)
        target = z_cm[np.argmin(np.abs(z_cm - center))]
        center_label = "Rangée centrale"
    else:
        # With an even number of rows, choose the second of the two central rows.
        target = z_cm[first + (last - first) // 2]
        center = target  # Place the detector at the crop's central row for this illustration.
        center_label = "Rangée centrale du crop"
    half = aperture_mm / 20
    lo, hi = center - half - target, center + half - target
    bottom = density.shape[0] * row_mm / 10 - target
    # Limit the overlay to the rows actually available in the planar matrix.
    bands = sigma_coverage_bands(sigmas_cm, max(lo, -target), min(hi, bottom))
    half_view = max(34.0, min(1.13 * max(sigmas_cm), 45.0))
    signals = density[np.abs(z_cm - target) <= half_view]
    positive = signals[signals > 0]
    if not positive.size:
        return
    if crop_bounds is None:
        y_limits = (min(half_view, bottom), max(-half_view, -target))
    else:
        y_limits = (last * row_mm / 10 - target, first * row_mm / 10 - target)
    fig, ax = plt.subplots(figsize=(9.2, 7.8 if crop_bounds is not None else 6.3))
    extent = (0, density.shape[1] * col_mm / 10,
              last * row_mm / 10 - target, first * row_mm / 10 - target)
    ax.imshow(density[first:last], extent=extent,
              cmap="gray_r", norm=PowerNorm(0.65, vmin=0, vmax=np.quantile(positive, 0.99)),
              interpolation="nearest")
    handles = []
    for index, ((sigma, width, spans), color) in enumerate(zip(bands, COLORS)):
        for a, b in spans:
            ax.axhspan(a, b, color=color, alpha=0.40, lw=0)
        # Distinguish the added shell from the total included width.
        label = f"σ = {sigma:g} cm, " + ("bande centrale" if index == 0 else "zone ajoutée")
        width_label = f"{width:.1f}".replace(".", ",").removesuffix(",0")
        handles.append(Patch(facecolor=color, alpha=0.65,
                             label=f"{label}\n{width_label} cm couverts au total"))
    for edge in (lo, hi):
        ax.axhline(edge, linestyle=(0, (4, 3)), color="#222222", lw=1.65, zorder=4)
    ax.axhline(0, color="#222222", lw=1.65, zorder=4)
    handles.extend([
        Line2D([], [], color="#222222", lw=1.65, label=center_label),
        Line2D([], [], color="#222222", lw=1.65, linestyle=(0, (4, 3)),
               label="Limites du champ visible"),
    ])
    ax.set(ylim=y_limits)
    ax.set_xlabel("Position transversale (cm)", fontsize=15)
    ax.set_ylabel("Distance à la rangée centrale (cm)", fontsize=15)
    ax.tick_params(labelsize=12)
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.025, 0.5),
              frameon=False, fontsize=12, labelspacing=1.1)
    title = "Bandes de ±σ au centre du crop" if crop_bounds else "Bandes de ±σ au milieu du balayage"
    fig.suptitle(f"{title}, {patient.upper()} {row['label']}",
                 fontsize=21, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    line._save(fig, out)


def run_cropped_coverage(dataset: study_layout.CycleDataset, sigmas_cm: tuple[float, ...],
                         out: Path) -> Path:
    """Render the same acquisition as figure 05, with the established profile crop."""
    aperture = planar_processing.DETECTOR_LONGITUDINAL_FOV_MM
    rows, _ = line.analyze_cycle(dataset.planar_dir, None, dataset.patient, dataset.cycle,
                                 aperture_mm=aperture, tau_us=planar_processing.DEAD_TIME_TAU_US,
                                 offset_mm=0)
    if not rows:
        raise ValueError("Aucune acquisition exploitable pour la figure 05.")
    row = rows[0]
    scans = line.ac.sorted_planar_scans(dataset.planar_dir)
    qspect = qspect_processing.load_qspect_study(dataset.qspect_dir)
    matches = planar_qspect_profile_crop.resolve_profile_crop_matches(scans, qspect, align_pa_to_ap=True)
    pair = []
    for scan, series, match in zip(scans, qspect, matches):
        time = dicom_loader.scan_datetime(scan)
        if time is not None and time.date() == row["date"]:
            pair.append((series, match))
    if (len(pair) != 1 or pair[0][0].get("study_date", "").replace("-", "")
            != row["date"].strftime("%Y%m%d")):
        raise ValueError("Le crop par profil de la figure 05 ne peut pas être apparié par date.")
    match = pair[0][1]
    bounds = (int(match["crop_top"]), int(match["crop_bottom"]))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "06_couverture_sigma_crop_complet.png"
    plot_central_sigma_coverage(row, aperture, sigmas_cm, dataset.patient, path, crop_bounds=bounds)
    middle = bounds[0] + (bounds[1] - bounds[0]) // 2
    print(f"{row['label']} ({row['date']}) : crop par profil {bounds[0]}:{bounds[1]}, "
          f"rangée centrale {middle} (indice à partir de zéro)", flush=True)
    return path


def plot_profiles(row: dict, scenarios: dict[float, dict[str, np.ndarray]], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.9), sharex=True, sharey=True)
    for ax, view in zip(axes, ("AP", "PA")):
        z_cm = row["rows_mm"] / 10.0
        ax.plot(z_cm, 100 * (row["heads"][view]["row_dtcf"] - 1), linewidth=2.4,
                color="#343434", label="Empreinte entière")
        for (sigma, factors), color in zip(scenarios.items(), COLORS):
            ax.plot(z_cm, 100 * (factors[view] - 1), linewidth=2, color=color,
                    label=f"σ = {sigma:g} cm")
        ax.set_title(view, fontsize=17, fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=12)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Correction (%)", fontsize=15)
    fig.supxlabel("Position axiale dans le planaire (cm)", fontsize=15)
    fig.suptitle(f"Correction par rangée avec et sans pondération, {row['label']}",
                 fontsize=21, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.91), ncol=len(scenarios) + 1, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0.025, 1, 0.89))
    line._save(fig, out)


def run_cycle(
    dataset: study_layout.CycleDataset, sigmas_cm: tuple[float, ...], out: Path,
) -> list[list]:
    aperture = planar_processing.DETECTOR_LONGITUDINAL_FOV_MM
    tau = planar_processing.DEAD_TIME_TAU_US
    rows, qc = line.analyze_cycle(dataset.planar_dir, None, dataset.patient, dataset.cycle,
                                 aperture_mm=aperture, tau_us=tau, offset_mm=0)
    out.mkdir(parents=True, exist_ok=True)
    report = [
        "Test exploratoire sans Q/SPECT, sans CTAC et sans recalibration.",
        f"Empreinte axiale héritée du modèle par rangée : {aperture:g} mm. Tau d'origine : {tau:g} µs.",
        f"Sigma gaussien en cm : {', '.join(f'{s:g}' for s in sigmas_cm)}.",
        "Pour une position de tête t, R_t est le taux large spectre des quatre fenêtres visibles.",
        "p_tj = taux visible de la rangée j / R_t. Les fractions p_tj somment à 1 si R_t > 0.",
        "Pour une cible i, G_ij = exp(-distance_ij² / (2 sigma²)). G_ii = 1.",
        "R_effectif_ti = R_t * somme_j(p_tj * G_ij). Les poids p_tj * G_ij ne sont pas renormalisés.",
        "Le DTCF de la rangée i est la moyenne pondérée par son exposition de F(R_effectif_ti).",
        "Le taux effectif n'est pas un taux de tête mesuré. Sigma n'est pas calibré.",
        "Quand sigma tend vers l'infini, on retrouve l'empreinte entière.",
        "On applique le facteur aux comptes du photopeak après TEW, AP et PA séparément, avant GM pixel.",
        "Le gain total n'est pas contraint à reproduire l'empreinte entière.",
        "Le nombre nominal de rangées est l'ouverture divisée par le pas axial.",
        "Les fractions visibles aux bords du détecteur et de l'image sont prises en compte.",
        "Figure 04 : tête AP à sa position de taux maximal. La cible illustrée est la rangée la plus proche",
        "du centre de la tête. Les traits à ±sigma indiquent un poids de ~0,61, non une coupure.",
        "La bande colorée montre G seul et s'arrête aux limites visibles, sans appliquer les comptes p.",
        "Figure 05 : au milieu du balayage, chaque couleur ajoute une bande entre deux distances sigma.",
        "Les bandes ±sigma sont tronquées au champ visible. Elles ne délimitent pas le support du poids G.",
        "Le J0 des figures est la première acquisition planaire datée disponible.",
        *qc, "",
    ]
    (out / "methodologie_et_controles.txt").write_text("\n".join(report), encoding="utf-8")
    if not rows:
        raise ValueError(f"Aucune acquisition exploitable dans {dataset.cycle}.")
    table = []
    for index, row in enumerate(rows):
        row_mm = row["pixel_spacing_mm"][0]
        timing = row["timing"]
        _, footprint, _ = line.moving_footprint(
            row["observed"].shape[0], row_mm, aperture,
            timing.scan_velocity_mm_per_s, timing.actual_frame_duration_s,
        )
        rates = {view: integrated_row_rates(row, view) for view in ("AP", "PA")}
        nominal_rows = aperture / row_mm
        max_visible_rows = int((footprint > 0).sum(axis=1).max())
        reference_gain = line._gain(row["observed"], row["corrected"])
        prefix = [row["date"], row["label"], nominal_rows, max_visible_rows]
        table.append([*prefix, "empreinte_entiere", "", reference_gain, 0.0])
        scenarios = {}
        for sigma in sigmas_cm:
            factors = {view: gaussian_row_factors(rates[view], footprint, row_mm, sigma * 10, tau)
                       for view in rates}
            gain = line._gain(row["observed"], corrected_gm(row, factors))
            table.append([*prefix, "gaussienne", sigma, gain, gain - reference_gain])
            scenarios[sigma] = factors
        if index == 0:
            plot_weights(row, footprint, sigmas_cm, out / "01_poids_rangées_visibles.png")
            plot_profiles(row, scenarios, out / "02_dtcf_par_rangée.png")
            plot_sigma_on_patient(row, footprint, aperture, sigmas_cm, dataset.patient,
                                  out / "04_portee_sigma_sur_planaire_AP.png")
            plot_central_sigma_coverage(row, aperture, sigmas_cm, dataset.patient,
                                        out / "05_couverture_sigma_position_centrale.png")
    with (out / "gains_par_acquisition.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "jour", "rangees_nominales", "rangees_max_meme_partielles",
                         "methode", "sigma_cm", "gain_gm_pct", "ecart_empreinte_entiere_pp"])
        writer.writerows(table)
    return table


def plot_summary(cycles: list[tuple[study_layout.CycleDataset, list[list]]],
                 sigmas_cm: tuple[float, ...], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.9, 5.0))
    labels = []
    modes = (None, *sigmas_cm)
    markers = ("o", "s", "^", "D")
    for index, (dataset, table) in enumerate(cycles):
        month = dataset.cycle[5:7]
        labels.append(f"{dataset.patient.upper()}\n{MONTH_NAMES_FR.get(month, month)} {dataset.cycle[:4]}")
        color = CYCLE_COLORS.get((dataset.patient, dataset.cycle), "#444444")
        for slot, (sigma, marker) in enumerate(zip(modes, markers)):
            values = [row[6] for row in table if row[5] == ("" if sigma is None else sigma)]
            x = index + (slot - (len(modes) - 1) / 2) * 0.16
            ax.scatter(np.full(len(values), x), values, color=color, marker=marker, s=44,
                       edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("Hausse du total en GM pixel (%)", fontsize=15)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    handles = [plt.Line2D([], [], marker=marker, linestyle="none", color="#444444",
                          label="Empreinte entière" if sigma is None else f"σ = {sigma:g} cm")
               for sigma, marker in zip(modes, markers)]
    fig.suptitle("Effet de la pondération gaussienne sur les comptes", fontsize=21, fontweight="bold")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91),
               ncol=len(modes), frameon=False, title="Un point par acquisition et par méthode",
               fontsize=12, title_fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    line._save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default=figure_layout.DEFAULT_PATIENT)
    parser.add_argument("--cycle", default=figure_layout.DEFAULT_CYCLE)
    parser.add_argument("--all-cycles", action="store_true")
    parser.add_argument("--crop-profile-only", action="store_true",
                        help="Générer uniquement la figure 06 sur le crop par profil.")
    parser.add_argument("--sigma-cm", nargs="+", type=float, default=DEFAULT_SIGMAS_CM)
    args = parser.parse_args()
    sigmas = tuple(sorted(set(args.sigma_cm)))
    if not 1 <= len(sigmas) <= 3 or any(not np.isfinite(s) or s <= 0 for s in sigmas):
        parser.error("Indiquer de un à trois sigmas positifs et finis.")
    selections = [d for d in study_layout.discover_cycles()
                  if args.all_cycles or (d.patient, d.cycle) == (args.patient, args.cycle)]
    if not selections:
        parser.error("Aucun cycle correspondant.")
    root = figure_layout.analysis_dir(line.__file__) / "ponderation_gaussienne"
    if sigmas != DEFAULT_SIGMAS_CM:
        root /= "sigma_" + "_".join(f"{s:g}" for s in sigmas) + "_cm"
    comparisons = []
    for dataset in selections:
        out = root / dataset.patient / dataset.cycle
        if args.crop_profile_only:
            print(run_cropped_coverage(dataset, sigmas, out), flush=True)
            continue
        comparisons.append((dataset, run_cycle(dataset, sigmas, out)))
        print(out, flush=True)
    if args.all_cycles and not args.crop_profile_only:
        csv_dir = root / "shared"
        csv_dir.mkdir(parents=True, exist_ok=True)
        plot_summary(comparisons, sigmas, csv_dir / "03_gain_total_tous_les_cycles.png")


if __name__ == "__main__":
    main()
