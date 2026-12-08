"""Redistribuer par groupes locaux le gain de temps mort estimé par rangée."""

from __future__ import annotations

import argparse
import csv
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from core import figure_layout, planar_processing, study_layout
from corrections.dead_time import dtcf_densite_empreinte as line
from corrections.dead_time.generate_planar_dead_time_report import CYCLE_COLORS, MONTH_NAMES_FR

# Import pyplot after the base module selects a noninteractive backend.
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator


def local_density(
    density: np.ndarray, spacing_mm: tuple[float, float], width_mm: float,
) -> np.ndarray:
    """Mean density in a centered physical neighborhood, truncated at image edges."""
    density = np.asarray(density, dtype=float)
    if (not np.isfinite(width_mm) or width_mm <= 0
            or not np.all(np.isfinite(spacing_mm)) or min(spacing_mm) <= 0):
        raise ValueError("Group width and pixel spacing must be positive and finite")
    kernel = tuple(2 * int(width_mm / (2 * spacing)) + 1 for spacing in spacing_mm)
    return (
        uniform_filter(density, size=kernel, mode="constant")
        / uniform_filter(np.ones_like(density), size=kernel, mode="constant")
    ).clip(min=0)


def redistribute(
    row_factor: np.ndarray, group_density: np.ndarray,
    primary: np.ndarray, strength: float,
) -> np.ndarray:
    """Vary the excess factor within each row, preserving its primary count gain."""
    if (primary.ndim != 2 or group_density.shape != primary.shape
            or row_factor.shape != primary.shape[:1]):
        raise ValueError("Incompatible primary counts, group density and row factors")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Local redistribution strength must be between 0 and 1")
    if np.any(np.isinf(row_factor)) or np.any(row_factor < 1):
        raise ValueError("Finite row factors must be at least 1")
    if (not np.all(np.isfinite(primary)) or np.any(primary < 0)
            or not np.all(np.isfinite(group_density)) or np.any(group_density < 0)):
        raise ValueError("Counts and group density must be finite and non-negative")
    mass = primary.sum(axis=1, keepdims=True)
    if np.any(np.isnan(row_factor) & (mass[:, 0] > 0)):
        raise ValueError("Primary counts outside the modeled scan footprint")
    mean_density = np.divide(
        (primary * group_density).sum(axis=1, keepdims=True), mass,
        out=np.zeros_like(mass, dtype=float), where=mass > 0,
    )
    denominator = group_density + mean_density
    score = np.divide(group_density, denominator,
                      out=np.full_like(group_density, 0.5, dtype=float),
                      where=denominator > 0)
    score_mean = np.divide(
        (primary * score).sum(axis=1, keepdims=True), mass,
        out=np.full_like(mass, 0.5, dtype=float), where=mass > 0,
    )
    modulation = np.where(mass > 0, score - score_mean, 0.0)
    excess = np.where(np.isnan(row_factor), 0.0, row_factor - 1.0)[:, None]
    return 1 + excess * (1 + strength * modulation)


def compare_scan(row: dict, width_mm: float, strength: float) -> tuple[np.ndarray, float]:
    """Return corrected GM and the largest count closure error per row and head."""
    corrected = {}
    closure = 0.0
    for view, primary in row["primary_by_head"].items():
        head = row["heads"][view]
        row_factor = head["row_dtcf"]
        density = local_density(head["density"], row["pixel_spacing_mm"], width_mm)
        local = redistribute(row_factor, density, primary, strength)
        corrected[view] = primary * local
        line_factors = np.where(np.isfinite(row_factor), row_factor, 1)
        delta = corrected[view].sum(axis=1) - primary.sum(axis=1) * line_factors
        closure = max(closure, float(np.max(np.abs(delta))))
    return line.ac.geometric_mean(corrected["AP"], corrected["PA"]), closure


def plot_example(
    row: dict, local: list[tuple[int, np.ndarray]], out: Path,
) -> None:
    observed = row["observed"]
    baseline = row["corrected"]
    mask = observed > 0
    if not np.any(mask):
        return
    valid = np.flatnonzero(np.any(mask, axis=1))
    window = slice(int(valid[0]), int(valid[-1]) + 1)
    row_mm, col_mm = row["pixel_spacing_mm"]
    extent = (0.0, observed.shape[1] * col_mm / 10,
              window.stop * row_mm / 10, window.start * row_mm / 10)
    def ratio(corrected: np.ndarray) -> np.ndarray:
        return np.divide(corrected, observed, out=np.full_like(observed, np.nan), where=mask)
    baseline_gain = 100 * (ratio(baseline) - 1)
    differences = [100 * (ratio(corrected) - ratio(baseline)) for _, corrected in local]
    scale = max(0.01, *(float(np.nanmax(np.abs(values))) for values in differences))
    fig, axes = plt.subplots(1, 1 + len(local), figsize=(4.6 * (1 + len(local)), 8),
                             sharey=True, squeeze=False, layout="constrained")
    ref, *panels = axes[0]
    image = ref.imshow(baseline_gain[window], extent=extent, cmap="viridis", vmin=0)
    ref.set_title("Correction par rangée", fontsize=16, fontweight="bold")
    ref.set_ylabel("Position axiale dans le planaire (cm)", fontsize=14)
    fig.colorbar(image, ax=ref, shrink=0.72, pad=0.03).set_label("Gain (%)", fontsize=14)
    for ax, (width_mm, _), difference in zip(panels, local, differences):
        image = ax.imshow(difference[window], extent=extent, cmap="RdBu_r",
                          norm=TwoSlopeNorm(0, -scale, scale))
        ax.set_title(f"Écart à la rangée\nGroupes de {width_mm / 10:g} cm",
                     fontsize=16, fontweight="bold")
    fig.colorbar(image, ax=panels, shrink=0.72, pad=0.03).set_label(
        "Écart à la correction par rangée (points de %)", fontsize=14,
    )
    for ax in axes[0]:
        ax.set_xlabel("Position transversale (cm)", fontsize=14)
        ax.tick_params(labelsize=12)
    fig.suptitle(f"Répartition du gain de temps mort, {row['label']}",
                 fontsize=21, fontweight="bold")
    line._save(fig, out)


def plot_summary(
    cycle_outputs: list[tuple[study_layout.CycleDataset, Path]],
    widths_mm: tuple[int, ...],
    out: Path,
) -> None:
    """Plot one point per acquisition and width using the current run's CSV files."""
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(13.0, 5.5))
    columns = ("ecart_local_max_absolu_vs_ligne_pp", "ecart_gain_gm_vs_ligne_pp")
    marks = ("o", "D")
    offsets = (-0.14, 0.14) if len(widths_mm) > 1 else (0.0,)
    labels = []
    years = {dataset.cycle[:4] for dataset, _ in cycle_outputs}
    for x, (dataset, cycle_out) in enumerate(cycle_outputs):
        year, month = dataset.cycle[:4], dataset.cycle[5:7]
        month_label = MONTH_NAMES_FR.get(month, month)
        labels.append(f"{dataset.patient.upper()}\n{month_label}"
                      + (f" {year}" if len(years) > 1 else ""))
        color = CYCLE_COLORS.get((dataset.patient, dataset.cycle), "#444444")
        with (cycle_out / "comparaison_groupes.csv").open(newline="", encoding="utf-8") as file:
            rows = [row for row in csv.DictReader(file) if row["methode"] == "groupe"]
        for width, marker, offset in zip(widths_mm, marks, offsets):
            group = [row for row in rows if int(row["largeur_groupe_mm"]) == width]
            for ax, column in zip(axes, columns):
                values = np.array([float(row[column]) for row in group])
                values = values[np.isfinite(values)]
                if values.size:
                    ax.scatter(np.full(values.shape, x + offset), values,
                               marker=marker, color=color, s=53, alpha=0.92,
                               edgecolors="white", linewidths=0.5, zorder=3)
    for ax, title in zip(axes, ("Écart local maximal", "Écart sur le total des comptes en GM pixel")):
        ax.set_title(title, fontsize=16, fontweight="bold", pad=10)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.48, len(labels) - 0.52)
        ax.tick_params(labelsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Écart absolu (points de %)", fontsize=14)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel("Écart signé (points de %)", fontsize=14)
    lo, hi = axes[1].get_ylim()
    axes[1].set_ylim(min(lo, 0), max(hi, 0))
    axes[1].axhline(0, color="#777777", linewidth=0.9)
    handles = [
        Line2D([], [], marker=marker, linestyle="none", color="#444444",
               label=f"Groupes de {width / 10:g} cm", markersize=7)
        for width, marker in zip(widths_mm, marks)
    ]
    fig.suptitle("Effet des groupes locaux par rapport à la correction par rangée",
                 fontsize=21, fontweight="bold")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91),
               ncol=len(handles), frameon=False, fontsize=12, title="Un point par acquisition",
               title_fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.87), w_pad=2.5)
    line._save(fig, out)


def _experiment_suffix(widths_mm: tuple[int, ...], strength: float) -> str:
    if widths_mm == (60, 120) and strength == 0.5:
        return ""
    widths_key = "_".join(map(str, widths_mm))
    return f"groupes_{widths_key}mm_force_{strength}"


def run_cycle(
    dataset: study_layout.CycleDataset, widths_mm: tuple[int, ...], strength: float,
) -> Path:
    if (not 1 <= len(widths_mm) <= 2
            or len(set(widths_mm)) != len(widths_mm)
            or any(not isinstance(width, Integral) or width <= 0 for width in widths_mm)):
        raise ValueError("Choose one or two distinct positive group widths in mm")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Local redistribution strength must be between 0 and 1")
    aperture = planar_processing.DETECTOR_LONGITUDINAL_FOV_MM
    tau = planar_processing.DEAD_TIME_TAU_US
    rows, qc = line.analyze_cycle(
        dataset.planar_dir, None, dataset.patient, dataset.cycle,
        aperture_mm=aperture, tau_us=tau, offset_mm=0.0,
    )
    out = figure_layout.patient_cycle_dir(
        line.__file__, dataset.patient, dataset.cycle, representation="groupes_locaux",
    )
    # Non-default runs must not overwrite the default experiment.
    suffix = _experiment_suffix(widths_mm, strength)
    if suffix:
        out /= suffix
    out.mkdir(parents=True, exist_ok=True)
    report = [
        "Balayage planaire, sans Q/SPECT ni facteurs Siemens.",
        f"Empreinte axiale de la tête {aperture:g} mm. Tau global par tête {tau:g} µs.",
        f"Voisinages glissants {', '.join(map(str, widths_mm))} mm. Force locale {strength:g}.",
        "Le taux large spectre des quatre fenêtres est intégré sur l'empreinte mobile.",
        "Le facteur par rangée est obtenu en moyennant les facteurs de tête pendant son exposition.",
        "On redistribue seulement le gain de cette rangée, selon la densité dans le voisinage.",
        "La taille des groupes et la force sont des hypothèses, pas des paramètres mesurés.",
        "Le total des comptes corrigés par rangée est conservé séparément sur AP et PA.",
        "La GM pixel après TEW peut changer légèrement, car elle n'est pas linéaire.",
        "Les mesures sont calculées sur l'image complète, sans correction d'atténuation.",
        "Les cartes excluent les pixels dont la GM avant temps mort est nulle.",
        "J0 désigne la première acquisition planaire datée, pas la date d'injection.",
        *qc, "",
    ]
    (out / "methodologie_et_controles.txt").write_text("\n".join(report), encoding="utf-8")
    if not rows:
        raise ValueError(f"Aucune acquisition analysable. Voir {out}")
    with (out / "comparaison_groupes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "date", "jour", "methode", "largeur_groupe_mm", "comptes_gm_avant",
            "comptes_gm_apres", "gain_gm_pct", "ecart_gain_gm_vs_ligne_pp",
            "ecart_local_max_absolu_vs_ligne_pp", "fermeture_rangée_tête_max_comptes",
        ])
        for i, row in enumerate(rows):
            observed, baseline = row["observed"], row["corrected"]
            baseline_gain = line._gain(observed, baseline)
            writer.writerow([row["date"], row["label"], "ligne", "", observed.sum(),
                             baseline.sum(), baseline_gain, 0, 0, 0])
            mask = observed > 0
            comparisons = []
            for width in widths_mm:
                corrected, closure = compare_scan(row, width, strength)
                gain = line._gain(observed, corrected)
                max_local = (100 * np.max(np.abs(corrected[mask] - baseline[mask])
                                          / observed[mask]) if mask.any() else np.nan)
                writer.writerow([
                    row["date"], row["label"], "groupe", width, observed.sum(),
                    corrected.sum(), gain, gain - baseline_gain, max_local, closure,
                ])
                comparisons.append((width, corrected))
            if i == 0:
                plot_example(row, comparisons, out / "01_gain_par_rangée_et_groupes.png")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default=figure_layout.DEFAULT_PATIENT)
    parser.add_argument("--cycle", default=figure_layout.DEFAULT_CYCLE)
    parser.add_argument("--all-cycles", action="store_true")
    parser.add_argument("--widths-mm", nargs="+", type=int, default=[60, 120])
    parser.add_argument("--strength", type=float, default=0.5)
    args = parser.parse_args()
    datasets = study_layout.discover_cycles()
    if not args.all_cycles:
        datasets = [d for d in datasets if (d.patient, d.cycle) == (args.patient, args.cycle)]
    if not datasets:
        parser.error("Aucun cycle correspondant.")
    widths_mm = tuple(args.widths_mm)
    errors = []
    cycle_outputs = []
    for dataset in datasets:
        try:
            out = run_cycle(dataset, widths_mm, args.strength)
            cycle_outputs.append((dataset, out))
            print(out, flush=True)
        except ValueError as error:
            errors.append(f"{dataset.patient} {dataset.cycle} : {error}")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    if args.all_cycles:
        shared = figure_layout.analysis_dir(line.__file__) / "groupes_locaux" / "shared"
        suffix = _experiment_suffix(widths_mm, args.strength)
        if suffix:
            shared /= suffix
        shared.mkdir(parents=True, exist_ok=True)
        summary = shared / "02_effet_local_et_total_par_cycle.png"
        plot_summary(cycle_outputs, widths_mm, summary)
        print(summary, flush=True)


if __name__ == "__main__":
    main()
