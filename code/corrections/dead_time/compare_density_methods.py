"""Comparer les corrections de temps mort sur une même image planaire après TEW."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from core import figure_layout, planar_processing, study_layout
from corrections.ct_attenuation import ct_attenuation_correction as ctac
from corrections.dead_time import dtcf_densite_empreinte as line
from corrections.dead_time import dtcf_densite_gaussienne as gaussian
from corrections.dead_time import dtcf_densite_groupes as groups
from corrections.dead_time.density_regional_metrics import measure_regions
from corrections.dead_time.dtcf_two_zone_hotspot import wide_spectrum_planar_image
from corrections.dead_time.generate_planar_dead_time_report import CYCLE_COLORS, MONTH_NAMES_FR
from quality_control.view_patient_images import load_ct_for_qspect_day

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


SIGMAS = {f"gaussienne_{sigma:g}": sigma for sigma in gaussian.DEFAULT_SIGMAS_CM}
METHODS = {
    "global": ("Global par tête", "#535353", "o"),
    "siemens": ("Siemens par FOV", "#9467BD", "P"),
    "empreinte": ("Empreinte entière", "#153E5C", "s"),
    **{key: (f"σ = {sigma:g} cm", color, marker)
       for (key, sigma), color, marker in zip(SIGMAS.items(), gaussian.COLORS, ("v", "^", "h"))},
    "groupes": ("Groupes locaux, 6 cm", "#8C5675", "D"),
}
PLANE = tuple(key for key in METHODS if key != "siemens")
GAUSSIAN_MAPS = ("empreinte", *SIGMAS)
BASE_MAPS = ("global", "siemens", "empreinte", "gaussienne_10", "groupes")
DECIMAL = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))


def make_gaussian_images(row: dict, sigmas: dict[str, float]) -> dict[str, np.ndarray]:
    """Apply any requested Gaussian widths before combining AP/PA."""
    aperture = planar_processing.DETECTOR_LONGITUDINAL_FOV_MM
    tau = planar_processing.DEAD_TIME_TAU_US
    row_mm, _ = row["pixel_spacing_mm"]
    timing = row["timing"]
    _, footprint, _ = line.moving_footprint(row["observed"].shape[0], row_mm, aperture,
                                           timing.scan_velocity_mm_per_s,
                                           timing.actual_frame_duration_s)
    rates = {view: gaussian.integrated_row_rates(row, view) for view in ("AP", "PA")}
    images = {}
    for key, sigma in sigmas.items():
        factors = {view: gaussian.gaussian_row_factors(rate, footprint, row_mm, sigma * 10, tau)
                   for view, rate in rates.items()}
        images[key] = gaussian.corrected_gm(row, factors)
    return images


def make_images(row: dict) -> dict[str, np.ndarray]:
    """Use the same positive AP/PA TEW images for all planar variants."""
    return {"global": row["observed"] * row["global_factor"], "empreinte": row["corrected"],
            "groupes": groups.compare_scan(row, 60, 0.5)[0], **make_gaussian_images(row, SIGMAS)}


def matched_crop(row: dict, images: dict[str, np.ndarray]) -> tuple | None:
    """Crop every method identically, without filling missing Siemens coverage."""
    ref = row.get("reference")
    if ref is None:
        return None
    first, last = ref["crop_top"], ref["crop_bottom"]
    observed = row["observed"]
    factors = np.asarray(ref["row_factors"], dtype=float)
    if factors.shape != observed.shape[:1] or not 0 <= first < last <= len(factors):
        return None
    crop = slice(first, last)
    factors = factors[crop]
    if not np.all(np.isfinite(factors)) or np.any(factors < 1):
        return None
    cropped = {name: image[crop] for name, image in images.items()}
    cropped["siemens"] = observed[crop] * factors[:, None]
    return observed[crop], cropped, first


def cycle_label(dataset: study_layout.CycleDataset) -> str:
    year, month = dataset.cycle[:4], dataset.cycle[5:7]
    return f"{dataset.patient.upper()}\n{MONTH_NAMES_FR.get(month, month)} {year}"


def plot_gains(rows: list[dict], methods: tuple[str, ...], title: str, out: Path,
               *, by_cycle: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(10.9, 5.0))
    x = np.arange(len(rows))
    step = 0.82 / len(methods)
    for index, key in enumerate(methods):
        method, color, marker = METHODS[key]
        values = [row[key] for row in rows]
        positions = x + (index - (len(methods) - 1) / 2) * step
        if by_cycle:
            ax.scatter(positions, values, c=[row["color"] for row in rows], label=method,
                       marker=marker, s=70, edgecolor="white", linewidth=0.7, zorder=3)
        else:
            bars = ax.bar(positions, values, 0.89 * step, color=color, label=method)
            if len(rows) <= 5:
                first_label = f"{values[0]:.2f}".replace(".", ",")
                ax.bar_label(bars, labels=[first_label, *([""] * (len(rows) - 1))],
                             fontsize=11, padding=3)
    handles, labels = ax.get_legend_handles_labels()
    if by_cycle:
        handles = [plt.Line2D([], [], marker=METHODS[key][2], linestyle="none",
                             color="#444444", markersize=8) for key in methods]
    ax.set_xticks(x, [row["label"] for row in rows])
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylabel("Hausse du total en GM pixel (%)", fontsize=15)
    ax.set_ylim(bottom=0)
    ax.margins(y=0.14)
    ax.tick_params(labelsize=12)
    ax.yaxis.set_major_formatter(DECIMAL)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=21, fontweight="bold")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91),
               ncol=len(methods), frameon=False, fontsize=11,
               title="Première acquisition disponible" if by_cycle else None)
    fig.tight_layout(rect=(0, 0, 1, 0.82 if by_cycle else 0.87))
    line._save(fig, out)


def plot_maps(observed: np.ndarray, images: dict[str, np.ndarray], row: dict, first: int,
              patient: str, out: Path, *, methods: tuple[str, ...], gaussian_only=False) -> None:
    """Use an identical absolute gain scale across the methods on the same support."""
    if not np.any(observed > 0):
        return
    methods = [key for key in methods if key in images]
    mask = observed > 0
    valid = np.flatnonzero(np.any(mask, axis=1))
    top, bottom = int(valid[0]), int(valid[-1] + 1)
    maps = {key: 100 * np.divide(image - observed, observed,
                                out=np.full_like(observed, np.nan), where=mask)
            for key, image in images.items()}
    norm = Normalize(vmin=0, vmax=max(0.01, max(float(np.nanmax(image)) for image in maps.values())))
    row_mm, col_mm = row["pixel_spacing_mm"]
    extent = (0, observed.shape[1] * col_mm / 10, (first + bottom) * row_mm / 10,
              (first + top) * row_mm / 10)
    fig, axes = plt.subplots(1, len(methods), figsize=(3.05 * len(methods) + 0.7, 5.8),
                              sharex=True, sharey=True, layout="constrained")
    for ax, key in zip(axes, methods):
        handle = ax.imshow(maps[key][top:bottom], extent=extent, cmap="viridis", norm=norm)
        method = METHODS[key][0]
        if key in SIGMAS and not gaussian_only:
            method = f"Gaussienne, {method}"
        ax.set_title(method.replace(", ", "\n"), fontsize=16, fontweight="bold")
        ax.tick_params(labelsize=12)
    axes[0].set_ylabel("Position axiale (cm)", fontsize=14)
    fig.supxlabel("Position transversale (cm)", fontsize=14)
    bar = fig.colorbar(handle, ax=axes, shrink=0.85, pad=0.02, format=DECIMAL)
    bar.set_label("Gain local (%)", fontsize=14)
    bar.ax.tick_params(labelsize=12)
    support = "sur le crop commun" if "siemens" in images else "sur l’image complète"
    title = "Effet de la largeur gaussienne" if gaussian_only else "Correction de temps mort"
    fig.suptitle(f"{title} {support}, {patient.upper()} {row['label']}",
                 fontsize=21, fontweight="bold")
    line._save(fig, out)


def plot_regional_gains(panels: list[tuple[str, list[dict], str]], xlabel: str, title: str,
                        out: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), sharex=True, sharey=True, squeeze=False,
                             figsize=(4.0 * len(panels) + 2.1, 4.9), layout="constrained")
    labels = [label for label, _, _ in METHODS.values()]
    colors = [color for _, color, _ in METHODS.values()]
    for ax, (panel_title, records, field) in zip(axes[0], panels):
        lookup = {record["methode"]: record[field] for record in records}
        values = np.array([lookup.get(method, np.nan) for method in METHODS])
        slots = np.flatnonzero(np.isfinite(values))
        bars = ax.barh(slots, values[slots], height=0.65, color=[colors[i] for i in slots])
        ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in values[slots]],
                     fontsize=11, padding=3)
        ax.set_title(panel_title, fontsize=16, fontweight="bold")
        ax.axvline(0, linewidth=0.85, color="#777777")
        ax.margins(x=0.22)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.22)
        ax.xaxis.set_major_formatter(DECIMAL)
        ax.tick_params(labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_yticks(np.arange(len(labels)), labels=labels)
    axes[0, 0].invert_yaxis()
    fig.supxlabel(xlabel, fontsize=15)
    fig.suptitle(title, fontsize=21, fontweight="bold")
    line._save(fig, out)


def plot_hot_mask(row: dict, hot: np.ndarray, first: int, patient: str, out: Path) -> None:
    """Show the fixed, method-independent hotspot mask on the common crop."""
    stop = first + hot.shape[0]
    wide = row["wide_spectrum_image"][first:stop]
    row_mm, col_mm = row["pixel_spacing_mm"]
    extent = (0, hot.shape[1] * col_mm / 10, stop * row_mm / 10, first * row_mm / 10)
    positive = wide[wide > 0]
    if not positive.size:
        return
    fig, ax = plt.subplots(figsize=(7.0, 6), layout="constrained")
    ax.imshow(wide, cmap="gray_r", norm=PowerNorm(0.62, vmin=0, vmax=np.quantile(positive, 0.99)),
              extent=extent)
    overlay = np.zeros((*hot.shape, 4))
    overlay[hot] = (0.87, 0.28, 0.03, 0.58)
    ax.imshow(overlay, extent=extent, interpolation="nearest")
    boundaries = {int(field[key]) for field in row["reference"]["mapped_fovs"]
                  for key in ("row_top", "row_bottom")}
    for border in sorted(boundaries):
        if first < border < stop:
            ax.axhline(border * row_mm / 10, color="#0072B2", linewidth=1.3, linestyle="--")
    for index, field in enumerate(row["reference"]["mapped_fovs"]):
        y = (field["row_top"] + field["row_bottom"]) * row_mm / 20.0
        number = field["fov"].scan_index
        ax.text(1.025, y, f"FOV {number}", transform=ax.get_yaxis_transform(),
                fontsize=12, va="center", color="#0072B2")
    ax.set_title(f"Zone chaude sur le crop commun, {patient.upper()} {row['label']}",
                 fontsize=21, fontweight="bold")
    ax.set_xlabel("Position transversale (cm)", fontsize=14)
    ax.set_ylabel("Position axiale (cm)", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(handles=[Patch(facecolor="#DB500F", label="10 % des pixels actifs les plus intenses"),
                       Line2D([], [], color="#0072B2", linestyle="--", label="Limites des FOV")],
              frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    line._save(fig, out)


def ctac_factors(dataset: study_layout.CycleDataset, row: dict, observed: np.ndarray) -> tuple:
    date = row["reference"].get("qspect_acquisition_datetime")
    if date is None or date.date() != row["date"]:
        raise ValueError("Date Q/SPECT manquante ou distincte de l’acquisition planaire.")
    ct = load_ct_for_qspect_day(dataset.qspect_dir, {"acquisition_datetime": date},
                               require_same_day=True)
    factor = ctac.apply_ct_attenuation_correction_to_crop(observed, ct)["ct_factor_resized"]
    if np.any(~np.isfinite(factor)) or np.any(factor <= 0):
        raise ValueError("La CTAC ne donne pas une carte finie et positive sur le crop.")
    return factor, ct["series_description"]


def write_regional_outputs(records: list[dict], hot_example: tuple | None, patient: str,
                           out: Path) -> None:
    if not records:
        return
    with (out / "gains_zones_fov_ctac.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if hot_example is not None:
        plot_hot_mask(*hot_example, patient, out / "05_zone_chaude_et_fov.png")
        day = hot_example[0]["label"]
        zone_panels = [(title, [r for r in records if r["jour"] == day and
                                r["fov"] is None and r["zone"] == zone], "gain_comptes_pct")
                       for zone, title in (("chaud", "Zone chaude"), ("hors_chaud", "Hors zone chaude"))]
        plot_regional_gains(zone_panels, "Hausse des comptes de la zone (%)",
                            f"Gains de comptes dans et hors de la zone chaude, {patient.upper()} {day}",
                            out / "06_gains_comptes_chaud_froid.png")
    day = records[0]["jour"]
    fovs = sorted({r["fov"] for r in records if r["jour"] == day and r["fov"] is not None})
    fov_panels = [(f"FOV {number}", [r for r in records if r["jour"] == day and
                                     r["fov"] == number and r["zone"] == "total"],
                   "ecart_gain_comptes_vs_siemens_pp") for number in fovs]
    plot_regional_gains(fov_panels, "Écart au gain Siemens (points de %)",
                       f"Écart de gain de comptes par FOV, {patient.upper()} {day}",
                       out / "07_ecart_comptes_par_fov_vs_siemens.png")
    ct = next((r for r in records if r["fov"] is None and r["zone"] == "total" and
               np.isfinite(r["gain_activite_pct"])), None)
    if ct is not None:
        day = ct["jour"]
        selected = [r for r in records if r["jour"] == day and r["fov"] is None and
                    r["zone"] == "total"]
        plot_regional_gains(
            [("Comptes avant CTAC", selected, "gain_comptes_pct"),
             ("Activité après CTAC", selected, "gain_activite_pct")],
            "Hausse par rapport à la méthode sans temps mort (%)",
            f"Effet du temps mort sur les comptes et l’activité, {patient.upper()} {day}",
            out / "08_gains_comptes_et_activite_ctac.png",
        )


def run_cycle(dataset: study_layout.CycleDataset, out: Path) -> dict | None:
    rows, qc = line.analyze_cycle(
        dataset.planar_dir, dataset.qspect_dir, dataset.patient, dataset.cycle,
        aperture_mm=planar_processing.DETECTOR_LONGITUDINAL_FOV_MM,
        tau_us=planar_processing.DEAD_TIME_TAU_US, offset_mm=0,
        wide_image_builder=wide_spectrum_planar_image,
    )
    out.mkdir(parents=True, exist_ok=True)
    full, crop, records = [], [], []
    example = crop_example = None
    regional, hot_example = [], None
    for row in rows:
        images = make_images(row)
        support = matched_crop(row, images)
        if example is None:
            example = (row["observed"], images, row, 0)
        comparisons = [("complet", row["observed"], images, full)]
        if support is not None:
            observed, cropped_images, first = support
            comparisons.append(("crop_commun", observed, cropped_images, crop))
            if crop_example is None:
                crop_example = (observed, cropped_images, row, first)
            try:
                attenuation, ct_description = ctac_factors(dataset, row, observed)
            except (ValueError, OSError, RuntimeError) as error:
                qc.append(f"{row['label']} : activité CTAC indisponible : {error}")
                attenuation, ct_description = None, ""
            dwell_s = row["timing"].local_dwell_time_s
            try:
                metrics, hot = measure_regions(
                    observed, cropped_images, row["reference"], first,
                    row.get("wide_spectrum_image"), attenuation, dwell_s,
                )
                regional.extend({"date": row["date"], "jour": row["label"],
                                 "crop_debut": first, "crop_fin": first + observed.shape[0],
                                 "serie_ct": ct_description, "dwell_s": dwell_s, **record}
                                for record in metrics)
                if hot is not None and hot_example is None:
                    hot_example = (row, hot, first)
            except ValueError as error:
                qc.append(f"{row['label']} : analyse régionale indisponible : {error}")
        elif "reference" in row:
            qc.append(f"{row['label']} : couverture Siemens absente ou incomplète sur le crop.")
        for name, observed, corrected, series in comparisons:
            values = {key: line._gain(observed, image) for key, image in corrected.items()}
            if not all(np.isfinite(list(values.values()))):
                qc.append(f"{row['label']} : aucun gain calculable sur {name}.")
                continue
            series.append({"label": row["label"], **values})
            for key in METHODS:
                if key in values:
                    records.append([row["date"], row["label"], name, key, observed.sum(),
                                    corrected[key].sum(), values[key]])
    (out / "methodologie_et_controles.txt").write_text("\n".join([
        "Même photopeak après TEW et même GM pixel pour toutes les méthodes.",
        "Le gain en comptes est relatif à la GM sans temps mort sur le même support.",
        "L'image complète ne comprend que les méthodes planaires.",
        "Siemens par FOV ne figure que sur le crop apparié. Comparateur, pas vérité de référence.",
        "Le taux large spectre est estimé sur l'image originale avant toute restriction au crop.",
        f"Sigmas gaussiens testés : {', '.join(f'{s:g}' for s in SIGMAS.values())} cm, non calibrés.",
        "Groupes locaux de largeur 6 cm, force 0,5.",
        "Les cartes de gain 03 et 04 utilisent la même échelle de couleurs dans chaque cycle.",
        "Les premières acquisitions disponibles sont présentées dans la synthèse de tous les cycles.",
        "Zone chaude : 10 % des pixels actifs les plus intenses de l'image complète large spectre",
        "AP/PA moyennée et lissée, définition du module DTCF hotspot. Pixels actifs : au moins",
        "1 % du maximum. Hors zone chaude : reste du crop commun, y compris les faibles signaux.",
        "On conserve le même masque pour toutes les corrections. Aucun ajustement au masque.",
        "Par FOV, une rangée couverte k fois contribue pour 1/k à chacun de ses champs.",
        "La référence Siemens utilise le DTCF réellement appliqué, donc moyenné dans les jonctions.",
        "Le gain local est rapporté aux comptes sans DTCF de la zone ou du FOV.",
        "La contribution au gain total prend pour dénominateur les comptes de tout le crop.",
        "Activité : somme des comptes corrigés pondérés par la même carte CTAC, divisée par dwell",
        f"et la même sensibilité ({planar_processing.CAMERA_SENSITIVITY_CPS_PER_MBQ:g} cps/MBq).",
        f"CT/ACCT du même jour, conversion {ctac.DEFAULT_CT_CONVERSION_METHOD}. Le gain CTAC",
        "est relatif à la même image avec CTAC mais sans DTCF. Activité du crop, pas corps entier.",
        "Le recalage de la carte CT reste celui du pipeline, approximatif. Aucun fit au Q/SPECT.",
        *qc, "",
    ]), encoding="utf-8")
    with (out / "comparaison_gains.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "jour", "support", "methode", "comptes_avant",
                         "comptes_apres", "gain_pct"])
        writer.writerows(records)
    if full:
        plot_gains(full, PLANE, "Effet du temps mort sur l’image planaire complète",
                   out / "01_gains_sur_image_complete.png")
    if crop:
        plot_gains(crop, tuple(METHODS), "Comparaison des corrections sur le même crop",
                   out / "02_gains_sur_crop_commun.png")
    if crop_example is not None or example is not None:
        args = (*(crop_example or example), dataset.patient)
        plot_maps(*args, out / "03_cartes_gains.png", methods=BASE_MAPS)
        plot_maps(*args, out / "04_cartes_tous_les_sigmas.png", methods=GAUSSIAN_MAPS, gaussian_only=True)
    write_regional_outputs(regional, hot_example, dataset.patient, out)
    if full:
        return {**full[0], "label": cycle_label(dataset),
                "color": CYCLE_COLORS.get((dataset.patient, dataset.cycle), "#444444")}
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default=figure_layout.DEFAULT_PATIENT)
    parser.add_argument("--cycle", default=figure_layout.DEFAULT_CYCLE)
    parser.add_argument("--all-cycles", action="store_true")
    args = parser.parse_args()
    datasets = [d for d in study_layout.discover_cycles()
                if args.all_cycles or (d.patient, d.cycle) == (args.patient, args.cycle)]
    if not datasets:
        parser.error("Aucun cycle correspondant.")
    root = figure_layout.analysis_dir(line.__file__) / "comparaison_methodes"
    first = []
    for dataset in datasets:
        out = root / dataset.patient / dataset.cycle
        result = run_cycle(dataset, out)
        if result:
            first.append(result)
        print(out, flush=True)
    if not first:
        parser.exit(1, "Aucune acquisition exploitable.\n")
    if args.all_cycles:
        (root / "shared").mkdir(parents=True, exist_ok=True)
        plot_gains(first, PLANE, "Effet du temps mort sur l’image complète, par cycle",
                   root / "shared" / "01_gains_premiere_acquisition_par_cycle.png", by_cycle=True)


if __name__ == "__main__":
    main()
