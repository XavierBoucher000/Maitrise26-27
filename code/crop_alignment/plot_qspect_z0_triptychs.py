"""Show the same longitudinal matrix center in Q/SPECT and in both planar views."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pydicom

from core import figure_layout, qspect_processing, study_layout
from corrections.ct_attenuation import attenuation_correction as ac
from crop_alignment import planar_qspect_profile_crop as profile
from crop_alignment.plot_qspect_center_on_planar import ANALYSIS, REPORT_NAME, CropCenter, parse_crop_centers
from quality_control.generate_dicom_metadata_headers import acquisition_date


OUTPUT_NAME = "centre_qspect_z0_trois_vues.png"
OUTPUT_ROOT = figure_layout.FIG_ROOT / "crop_alignment" / "déplacement centre qpsect"
DATE_TAGS = ["AcquisitionDateTime", "AcquisitionDate", "SeriesDate", "StudyDate", "PixelSpacing"]


def image_extent(shape: tuple[int, int], spacing_mm: tuple[float, float], center: float) -> tuple[float, ...]:
    """Extent in cm with pixel centers at integers and the given row at zero."""
    height, width = shape
    dy, dx = (value / 10.0 for value in spacing_mm)
    return (-width * dx / 2, width * dx / 2, (height - center - 0.5) * dy, (-center - 0.5) * dy)


def render_triptych(
    raw_planar: np.ndarray, projection: np.ndarray, crop: CropCenter,
    planar_spacing: tuple[float, float], qspect_spacing: tuple[float, float],
    *, patient: str, when: str, output: Path,
) -> None:
    if not 0 <= crop.first_row < crop.stop_row <= raw_planar.shape[0]:
        raise ValueError(f"Invalid saved planar crop on {patient}, {when}")
    planar_crop = raw_planar[crop.first_row:crop.stop_row]
    crop_relative = crop.row - crop.first_row
    q_center = (projection.shape[0] - 1) / 2
    extents = [
        image_extent(projection.shape, qspect_spacing, q_center),
        image_extent(planar_crop.shape, planar_spacing, crop_relative),
        image_extent(raw_planar.shape, planar_spacing, crop.row),
    ]
    y_top = min(extent[3] for extent in extents)
    y_bottom = max(extent[2] for extent in extents)
    half_width = max(extent[1] for extent in extents)
    line_color, bounds_color = "#FFE04B", "#70D9F3"
    planar_max = profile._display_vmax(raw_planar)
    q_max = profile._display_vmax(projection)

    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12.0, 8.6))
    values = (
        ("Q/SPECT coronal", "Z = 0 dans la matrice", projection, q_max),
        ("Planaire cropé par profil", f"Rangée locale {crop_relative:g}", planar_crop, planar_max),
        ("Planaire complet", f"Rangée sur le brut {crop.row:g}", raw_planar, planar_max),
    )
    for i, (ax, (title, caption, image, vmax), extent) in enumerate(zip(axes, values, extents)):
        ax.imshow(image, cmap="gray", vmin=0, vmax=vmax, origin="upper", extent=extent,
                  interpolation="nearest")
        center_line, = ax.plot(extent[:2], [0, 0], color=line_color, linewidth=2.2, zorder=4)
        center_line.set_path_effects([effects.Stroke(linewidth=3.5, foreground="#212121"), effects.Normal()])
        if i == 2:
            for edge in extents[1][2:]:
                ax.axhline(edge, color=bounds_color, linewidth=1.5, linestyle="--")
        ax.set_title(title, fontsize=17, fontweight="bold", pad=30)
        ax.text(0.5, 1.025, caption.replace(".", ","), ha="center", va="bottom",
                transform=ax.transAxes, fontsize=13)
        ax.set_xlim(-half_width, half_width)
        ax.set_ylim(y_bottom, y_top)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=12, left=(i == 0), labelleft=(i == 0))
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        if i:
            ax.spines["left"].set_visible(False)

    axes[0].set_ylabel("Position longitudinale (cm, relative au centre)", fontsize=15)
    fig.suptitle("Report du centre Q/SPECT sur le planaire", fontsize=22, fontweight="bold", y=0.985)
    status = "" if crop.accepted else " · crop de repli"
    fig.text(0.5, 0.928, f"{patient.upper()} · J{crop.day} · {when}{status}", ha="center", fontsize=14)
    fig.legend(
        handles=[
            Line2D([], [], color=line_color, linewidth=2.2,
                   path_effects=[effects.Stroke(linewidth=3.5, foreground="#212121"), effects.Normal()],
                   label="Centre Q/SPECT reporté par le crop"),
            Line2D([], [], color="#087583", linestyle="--", linewidth=1.5, label="Limites du crop"),
        ],
        loc="lower center", bbox_to_anchor=(0.53, 0.045), ncol=2, frameon=False, fontsize=12,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.82, bottom=0.12, wspace=0.10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _date_from_source(path: Path) -> tuple[str, pydicom.dataset.Dataset]:
    ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=DATE_TAGS)
    return acquisition_date(ds, path.parent)[0], ds


def run(data_dir: Path, crops_root: Path, output_dir: Path) -> int:
    count = 0
    for cycle in study_layout.discover_cycles(data_dir):
        report = crops_root / cycle.patient / cycle.cycle / REPORT_NAME
        if not report.is_file():
            print(f"Sans crop enregistré : {cycle.patient}/{cycle.cycle}", flush=True)
            continue
        records = {record.day: record for record in parse_crop_centers(report.read_text(encoding="utf-8"))}
        scans = defaultdict(list)
        for scan in ac.sorted_planar_scans(cycle.planar_dir):
            when, _ = _date_from_source(Path(scan["images"][0]["path"]))
            scans[when].append(scan)
        written = 0
        for series in qspect_processing.find_qspect_series_dirs(cycle.qspect_dir):
            first = next(series.glob("*.dcm"))
            ds = pydicom.dcmread(first, stop_before_pixels=True, specific_tags=["SeriesDescription"])
            label = qspect_processing.day_label(ds.SeriesDescription, 0)
            day = int(label[3:])
            if day not in records:
                continue
            when, geometry = _date_from_source(first)
            candidates = scans[when]
            if len(candidates) != 1:
                raise ValueError(f"{cycle.patient}/{cycle.cycle} {when}: {len(candidates)} candidats planaires")
            scan = candidates[0]
            planar = ac.tew_geometric_mean_for_scan(scan, align_pa_to_ap=True)["image"]
            qspect = qspect_processing.load_qspect_series(series)
            projection = ac.qspect_coronal_projections(qspect)["mean_projection"]
            spacing = tuple(float(value) for value in scan["images"][0]["pixel_spacing"])
            render_triptych(
                planar, projection, records[day], spacing,
                (profile.qspect_slice_spacing_mm(qspect), float(geometry.PixelSpacing[1])),
                patient=cycle.patient, when=when,
                output=output_dir / cycle.patient / cycle.cycle / f"J{day}_{when}_{OUTPUT_NAME}",
            )
            written += 1
        if written != len(records):
            raise ValueError(f"{cycle.patient}/{cycle.cycle}: {written}/{len(records)} crops représentés")
        print(f"{cycle.patient}/{cycle.cycle}: {written} figure(s)", flush=True)
        count += written
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=study_layout.DATA_DIR)
    parser.add_argument("--crops-root", type=Path, default=figure_layout.analysis_dir(ANALYSIS))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(f"Total : {run(args.data_dir, args.crops_root, args.output_dir)} figures — {args.output_dir}")


if __name__ == "__main__":
    main()
