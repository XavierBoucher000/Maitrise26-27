"""Compare the existing line and pixel hotspot DTCFs on identical planar counts."""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from corrections.dead_time import dtcf_two_zone_hotspot as hotspot
from core import figure_layout, study_layout
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, PowerNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


OUTPUT_DIR = figure_layout.shared_dir(hotspot.__file__)
METHODS = {"pic": "Pic le plus proche", "plancher": "Plancher strict", "continu": "Profil continu"}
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
    args = parser.parse_args()
    run(args.data_dir, args.metadata, args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
