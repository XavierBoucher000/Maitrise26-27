"""Track the Q/SPECT matrix center inferred from the saved profile crops."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator, MaxNLocator
import numpy as np
import pydicom

from core import figure_layout, study_layout
from crop_alignment.planar_fov_dtcf_map import CYCLE_COLORS, cycle_display_label


ANALYSIS = "planar_qspect_profile_crop"
REPORT_NAME = "planar_qspect_profile_match_report.txt"
FIGURE_NAME = "centre_qspect_z0_sur_planaire.png"
TABLE_NAME = "centre_qspect_z0_par_acquisition.txt"


@dataclass(frozen=True)
class CropCenter:
    day: int
    first_row: int
    stop_row: int
    accepted: bool

    @property
    def row(self) -> float:
        """Project matrix-centered Z=0 to the middle of the saved [top, stop) support."""
        return (self.first_row + self.stop_row - 1) / 2.0


def parse_crop_centers(report: str) -> list[CropCenter]:
    centers: dict[int, CropCenter] = {}
    for line in report.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) != 10 or not (day := re.fullmatch(r"Day(\d+)", fields[1])):
            continue
        start, stop = map(int, fields[3].split(":"))  # Applied crop, not initial crop.
        key = int(day[1])
        if start < 0 or stop <= start or key in centers or fields[9] not in ("True", "False"):
            raise ValueError(f"Invalid crop entry: {line}")
        centers[key] = CropCenter(key, start, stop, fields[9] == "True")
    if not centers:
        raise ValueError("The report contains no applied profile crops")
    return [centers[k] for k in sorted(centers)]


def planar_geometry(study_dir: Path) -> tuple[int, float]:
    """Read the original planar matrix and spacing, not the crop dimensions."""
    geometries = set()
    for folder in study_dir.iterdir():
        if not folder.is_dir():
            continue
        first = next(folder.glob("*.dcm"), None)
        if first is None:
            continue
        ds = pydicom.dcmread(
            first, stop_before_pixels=True,
            specific_tags=["SeriesDescription", "Rows", "PixelSpacing"],
        )
        if str(ds.get("SeriesDescription", "")).strip().upper() != "WB RAPIDE":
            continue
        geometries.add((int(ds.Rows), round(float(ds.PixelSpacing[0]), 8)))
    if len(geometries) != 1:
        raise ValueError(f"Need one verified WB RAPIDE row grid per cycle: {study_dir.name}")
    return geometries.pop()


def _decimal(value: float, _pos: int = 0) -> str:
    return f"{value:g}".replace(".", ",").replace("-", "−")


def plot_centers(
    groups: dict[tuple[str, str], list[CropCenter]], spacing_mm: float,
    reference_row: float, *, median_reference: bool, path: Path,
) -> None:
    def to_cm(row):
        return (row - reference_row) * spacing_mm / 10

    def to_row(cm):
        return cm * 10 / spacing_mm + reference_row

    fig, ax = plt.subplots(figsize=(12.7, 5.8))
    reference_type = "Médiane des crops par profil" if median_reference else "Rangée de référence fournie"
    ax.axhline(
        0, color="#333333", linewidth=1.4, linestyle="--",
        label=f"{reference_type} : rangée {_decimal(reference_row)}",
    )
    tick_positions, tick_labels = [], []
    start = 0.0
    legend_fallback = False
    for (patient, cycle), records in groups.items():
        xs = start + np.arange(len(records))
        color = CYCLE_COLORS.get((patient, cycle), "#333333")
        if start:
            ax.axvline(start - 0.95, color="#DBDBDB", linewidth=0.8)
        ys = to_cm(np.asarray([record.row for record in records]))
        accepted = np.asarray([record.accepted for record in records])
        ax.plot(xs, np.where(accepted, ys, np.nan), "o-", color=color,
                linewidth=1.7, markersize=8, zorder=3)
        if not np.all(accepted):
            ax.scatter(xs[~accepted], ys[~accepted], s=70, edgecolors=color, facecolors="none",
                       linewidths=1.6, zorder=3,
                       label=None if legend_fallback else "Crop de repli (non validé par le profil)")
            legend_fallback = True
        ax.text(
            xs.mean(), -0.13, cycle_display_label(patient, cycle).replace(" — ", "\n", 1),
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            color=color, fontsize=12, fontweight="bold",
        )
        tick_labels.extend(f"J{record.day}" for record in records)
        tick_positions.extend(xs)
        start = float(xs[-1]) + 1.9

    ax.set_title("Centre Q/SPECT (Z = 0) reporté sur le planaire brut",
                 fontsize=22, fontweight="bold", pad=47)
    ax.set_ylabel("Écart à la médiane (cm)" if median_reference
                  else "Écart à la rangée de référence (cm)", fontsize=15)
    ax.set_xticks(tick_positions, tick_labels)
    ax.tick_params(labelsize=12)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(FuncFormatter(_decimal))
    position = ax.secondary_yaxis("right", functions=(to_row, to_cm))
    position.set_ylabel("Rangée du planaire brut (indice, origine 0)", fontsize=14)
    position.yaxis.set_major_locator(MultipleLocator(20))
    position.tick_params(labelsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.spines["top"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.012), frameon=False, fontsize=12)
    fig.subplots_adjust(left=0.11, right=0.89, bottom=0.21, top=0.80)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(data_dir: Path, crops_root: Path, output_dir: Path, reference_row: float | None) -> None:
    groups: dict[tuple[str, str], list[CropCenter]] = {}
    grids: set[tuple[int, float]] = set()
    omitted_cycles = []
    for dataset in study_layout.discover_cycles(data_dir):
        report_path = crops_root / dataset.patient / dataset.cycle / REPORT_NAME
        if not report_path.is_file():
            omitted_cycles.append(f"{dataset.patient}/{dataset.cycle}")
            continue
        centers = parse_crop_centers(report_path.read_text(encoding="utf-8"))
        num_rows, spacing_mm = planar_geometry(dataset.planar_dir)
        if spacing_mm <= 0 or any(center.stop_row > num_rows for center in centers):
            raise ValueError(f"Invalid row geometry for {dataset.patient}/{dataset.cycle}")
        grids.add((num_rows, spacing_mm))
        groups[(dataset.patient, dataset.cycle)] = centers
    if len(grids) != 1:
        raise ValueError("Comparison needs one common original planar row grid")
    num_rows, spacing_mm = grids.pop()
    accepted = [c.row for centers in groups.values() for c in centers if c.accepted]
    median_reference = reference_row is None
    if median_reference:
        if not accepted:
            raise ValueError("No accepted profile crop to compute the reference")
        reference_row = float(np.median(accepted))
    if not np.isfinite(reference_row) or not 0 <= reference_row <= num_rows - 1:
        raise ValueError("Reference row must lie inside the original planar matrix")

    ref_type = "Médiane des crops acceptés (repère descriptif)" if median_reference else "Repère fourni"
    note = [
        "Projection sur l'image planaire brute du centre de la matrice Q/SPECT (Z local = 0).",
        "Le recalage longitudinal existant donne le premier indice (inclus) et le dernier "
        "indice (exclu) du support rééchantillonné. Leur milieu en indices de pixels est "
        "(premier + dernier - 1) / 2. Ces rangées sont estimées par profil, pas validées "
        "par un repère de table indépendant.",
        f"Grille longitudinale : {num_rows} rangées de {spacing_mm:g} mm; indices à partir de 0.",
        f"Référence : {_decimal(reference_row)}. {ref_type}.",
        "Un écart positif indique une rangée d'indice plus élevé.",
        "",
        "Patient   Cycle                Jour   Début   Fin excl.  Rangée Z=0   Écart (cm)   Profil",
    ]
    for (patient, cycle), centers in groups.items():
        for c in centers:
            shift_cm = (c.row - reference_row) * spacing_mm / 10.0
            status = "Accepté" if c.accepted else "Repli"
            note.append(
                f"{patient.upper():<9} {cycle:<20} J{c.day:<5} {c.first_row:>5} {c.stop_row:>10}"
                f" {c.row:>11.1f} {shift_cm:>+11.2f}   {status}"
            )
    if omitted_cycles:
        note.extend(("", "Cycles sans rapport de crop : " + ", ".join(omitted_cycles)))
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_centers(groups, spacing_mm, reference_row, median_reference=median_reference,
                 path=output_dir / FIGURE_NAME)
    (output_dir / TABLE_NAME).write_text("\n".join(note) + "\n", encoding="utf-8")
    print(f"{sum(map(len, groups.values()))} acquisitions / {len(groups)} cycles; référence : {reference_row:g}")
    print(output_dir / FIGURE_NAME)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=study_layout.DATA_DIR)
    parser.add_argument("--crops-root", type=Path, default=figure_layout.analysis_dir(ANALYSIS))
    parser.add_argument("--output-dir", type=Path, default=figure_layout.shared_dir(ANALYSIS))
    parser.add_argument("--reference-row", type=float, help="Fixed zero-based index, if independently known")
    args = parser.parse_args()
    run(args.data_dir, args.crops_root, args.output_dir, args.reference_row)


if __name__ == "__main__":
    main()
