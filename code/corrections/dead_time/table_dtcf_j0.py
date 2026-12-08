"""Tables des gains de comptes aux vrais J0 et aux premières acquisitions appariées."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from core import figure_layout, planar_processing, study_layout
from corrections.ct_attenuation import ct_attenuation_correction as ctac
from corrections.dead_time import dtcf_densite_empreinte as line
from corrections.dead_time import dtcf_densite_groupes as groups
from corrections.dead_time.audit_density_dtcf_fov import fmt
from corrections.dead_time.compare_density_methods import ctac_factors, make_gaussian_images, matched_crop
from corrections.dead_time.density_regional_metrics import measure_regions
from corrections.dead_time.generate_planar_dead_time_report import CYCLE_COLORS, MONTH_NAMES_FR
from corrections.dead_time.sigma_sweep_table import CANDIDATES

import matplotlib.pyplot as plt


METHODS = {
    "siemens": "Siemens par FOV",
    "global": "Global par tête",
    "empreinte": "Empreinte entière",
    "groupes_6": "Groupes locaux, 6 cm",
    "groupes_12": "Groupes locaux, 12 cm",
    **{k: f"Gaussienne σ = {s:g} cm".replace(".", ",") for k, s in CANDIDATES.items()},
}


@dataclass
class Case:
    day: int
    date: str
    count_gains: dict[tuple[str, int | None], float]
    native: dict[int, float]
    ctac_gains: dict[str, float]


def reference_day(label: str) -> int:
    match = re.fullmatch(r"(?:Day|J)\s*(\d+)", label.strip(), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Jour inconnu dans le libellé Q/SPECT : {label!r}")
    return int(match.group(1))


def collect_cycle(dataset: study_layout.CycleDataset, qc: list[str]) -> tuple[Case | None, Case | None]:
    """Select real Day0 and first available; never relabel Day1 as Day0."""
    rows, messages = line.analyze_cycle(
        dataset.planar_dir, dataset.qspect_dir, dataset.patient, dataset.cycle,
        aperture_mm=planar_processing.DETECTOR_LONGITUDINAL_FOV_MM,
        tau_us=planar_processing.DEAD_TIME_TAU_US, offset_mm=0,
    )
    prefix = f"{dataset.patient.upper()} {dataset.cycle}"
    qc.extend(f"{prefix} : {msg}" for msg in messages)
    eligible: list[tuple[int, dict]] = []
    for row in rows:
        if "reference" in row:
            try:
                eligible.append((reference_day(row["reference"]["label"]), row))
            except ValueError as error:
                qc.append(f"{prefix} : {error}")
    eligible.sort(key=lambda item: item[1]["date"])
    day_zero = [pair for pair in eligible if pair[0] == 0]
    if len(day_zero) != 1:
        qc.append(f"{prefix} : aucun J0 utilisable sans ambiguïté.")
    if not eligible:
        return None, None

    def measure(pair: tuple[int, dict]) -> Case | None:
        day, row = pair
        images = make_gaussian_images(row, CANDIDATES)
        images.update({
            "global": row["observed"] * row["global_factor"],
            "empreinte": row["corrected"],
            "groupes_6": groups.compare_scan(row, 60, 0.5)[0],
            "groupes_12": groups.compare_scan(row, 120, 0.5)[0],
        })
        support = matched_crop(row, images)
        if support is None:
            qc.append(f"{prefix} J{day} : crop sans couverture Siemens complète.")
            return None
        observed, corrected, first = support
        ref = row["reference"]
        native = {int(f["fov"].scan_index): 100 * (float(factor) - 1)
                  for f, factor in zip(ref["mapped_fovs"], ref["dtcf_values"], strict=True)}
        try:
            weights, _ = ctac_factors(dataset, row, observed)
        except (ValueError, OSError, RuntimeError) as error:
            qc.append(f"{prefix} J{day} : CTAC indisponible : {error}")
            weights = None
        records, _ = measure_regions(
            observed, corrected, ref, first, None, weights, row["timing"].local_dwell_time_s,
        )
        return Case(day, row["date"].isoformat(),
                    {(r["methode"], r["fov"]): r["gain_comptes_pct"] for r in records},
                    native, {r["methode"]: r["gain_activite_pct"] for r in records if r["fov"] is None})

    first = measure(eligible[0])
    j0 = None
    if len(day_zero) == 1:
        j0 = first if day_zero[0] is eligible[0] else measure(day_zero[0])
    return j0, first


def title_for(dataset: study_layout.CycleDataset, case: Case | None) -> str:
    year, month = dataset.cycle[:4], dataset.cycle[5:7]
    return (f"{dataset.patient.upper()}\n{MONTH_NAMES_FR.get(month, month)} {year}\n"
            + ("J0 non apparié" if case is None else f"J{case.day}, {case.date}"))


def draw_table(columns: list[tuple[study_layout.CycleDataset, Case | None]], out: Path, *,
               title: str, field: int | None = None, activity: bool = False) -> None:
    labels = METHODS if field is None else {"siemens_native": "Siemens d’origine", **METHODS}
    matrix = []
    for method, label in labels.items():
        cells = [label]
        for _, case in columns:
            if case is None:
                value = np.nan
            elif activity:
                value = case.ctac_gains.get(method, np.nan)
            elif method == "siemens_native":
                value = case.native.get(field, np.nan)
            else:
                value = case.count_gains.get((method, field), np.nan)
            cells.append(f"{fmt(value, 2)} %" if np.isfinite(value) else "—")
        matrix.append(cells)
    fig, ax = plt.subplots(figsize=(11.8, 1.28 + 0.272 * len(matrix)))
    ax.set_axis_off()
    headers = ["Méthode", *(title_for(dataset, case) for dataset, case in columns)]
    table = ax.table(cellText=matrix, colLabels=headers, cellLoc="right", colLoc="center",
                     colWidths=[0.245] + [0.755 / len(columns)] * len(columns),
                     bbox=[0.012, 0.0, 0.976, 1.0])
    table.auto_set_font_size(False)
    table.set_fontsize(12.0)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD0D5")
        cell.set_linewidth(0.55)
        cell.PAD = 0.14
        if i == 0:
            cell.set_height(cell.get_height() * 2.15)
            cell.set_facecolor("#E9EDF2")
            if j == 0:
                cell.set_text_props(fontweight="bold", color="#1D2730", ha="left")
            else:
                dataset, _ = columns[j - 1]
                cell.set_text_props(fontweight="bold", color=CYCLE_COLORS.get(
                    (dataset.patient, dataset.cycle), "#343434"))
        else:
            method = list(labels)[i - 1]
            cell.set_facecolor("#EAF0F7" if method.startswith("siemens")
                               else "#F5F6F8" if i % 2 == 0 else "white")
            cell.set_text_props(color="#151B22", ha="left" if j == 0 else "right",
                                fontweight="bold" if method.startswith("siemens") else "normal")
    fig.suptitle(title, fontsize=21, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.025, right=0.975, top=0.915, bottom=0.025)
    line._save(fig, out)


def methodology(qc: list[str]) -> str:
    return "\n".join([
        "Méthode de comparaison des corrections de temps mort",
        "",
        "1. Acquisitions retenues",
        "Les tableaux utilisent le même planaire AP/PA et le même crop par profil pour toutes",
        "les méthodes d’une acquisition. J0 désigne le libellé Day0 du Q/SPECT apparié.",
        "Une première acquisition Day1 reste J1. Un tiret indique qu’aucune valeur",
        "n’est disponible sur le support et au jour demandés. Le tableau 02 donne",
        "la première acquisition appariée de chaque cycle avec son vrai libellé.",
        "",
        "2. Comptes et taux de départ",
        "La correction TEW est appliquée au photopeak des vues AP et PA séparément.",
        "Après alignement PA sur AP, la moyenne géométrique pixel par pixel sans temps",
        "mort sert de référence pour les gains de comptes.",
        "Le taux large spectre utilisé pour estimer le temps mort vient de la somme des",
        f"quatre fenêtres brutes ({planar_processing.DEAD_TIME_WIDE_WINDOW_LABEL}).",
        "On applique le facteur aux comptes après TEW, pas à la somme des quatre fenêtres.",
        "",
        "3. Méthodes comparées",
        "Global par tête. Le taux moyen de chaque tête est le total large spectre divisé",
        f"par la durée du balayage. La relation de Frezza, avec τ = {planar_processing.DEAD_TIME_TAU_US:g} µs,",
        "donne un facteur unique par tête.",
        "",
        "Empreinte entière. À chaque position du balayage, on estime le taux vu par la tête",
        f"en sommant les taux des rangées visibles dans une empreinte axiale de "
        f"{planar_processing.DETECTOR_LONGITUDINAL_FOV_MM / 10:g} cm.",
        "Le taux d’une rangée provient de ses comptes divisés par son temps de visibilité.",
        "La correction attribuée à une rangée est la moyenne des facteurs calculés pendant",
        "son exposition, pondérée par la fraction visible à chaque position.",
        "",
        "Gaussiennes. Pour une rangée cible i, chaque rangée visible j contribue avec",
        "le poids G(i,j) = exp(−d(i,j)² / (2σ²)), où d est la distance axiale.",
        "La rangée cible garde un poids de 1. À une distance σ, le poids vaut environ 0,61.",
        "On multiplie la part de taux de chaque rangée par ce poids, sans renormaliser,",
        "puis on applique Frezza au taux pondéré et on moyenne les facteurs sur l’exposition.",
        "Le champ visible reste le même pour tous les σ. Les bandes ±σ ne sont pas des",
        "coupures. Une gaussienne très large redonne la méthode par empreinte entière.",
        "",
        "Groupes locaux. Les voisinages de 6 ou 12 cm redistribuent le gain de la méthode",
        "par empreinte entière selon la densité large spectre locale, avec une force de 0,5.",
        "Le total corrigé par rangée est conservé séparément sur AP et PA. Il peut changer",
        "légèrement après leur moyenne géométrique. Cette redistribution ne réduit pas",
        "le taux avant Frezza, contrairement à la pondération gaussienne.",
        "",
        "Siemens par FOV. Le facteur fourni pour chaque champ est reporté sur le même",
        "crop planaire. Sur les rangées en chevauchement, on moyenne les facteurs",
        "des champs qui se chevauchent. La ligne « Siemens d’origine » affiche le gain",
        "théorique du FOV avant cette moyenne. « Siemens par FOV » donne le gain effectif.",
        "",
        "4. Lecture des pourcentages",
        "Gain de comptes (%) = 100 × (comptes corrigés / comptes sans DTCF − 1).",
        "On somme les comptes sur le support avant de diviser. Ce n’est pas une moyenne",
        "simple des facteurs par pixel ou par FOV. Pour le bilan par FOV, une rangée",
        "appartenant à k champs contribue pour 1/k à chacun, sans doubler les comptes.",
        "Un écart entre deux gains, par exemple 3 % et 4 %, est d’un point de pourcentage.",
        "",
        "5. Activité après CTAC",
        "On applique à toutes les méthodes la même carte CTAC du CT/ACCT du même jour,",
        f"avec la conversion du projet ({ctac.DEFAULT_CT_CONVERSION_METHOD}). L’activité estimée",
        "sur le crop est la somme des comptes pondérés par la CTAC, divisée par le temps",
        f"local de passage et la sensibilité ({planar_processing.CAMERA_SENSITIVITY_CPS_PER_MBQ:g} cps/MBq).",
        "Le gain d’activité est calculé par rapport à la CTAC sans DTCF. Le tableau ne",
        "représente pas l’activité du corps entier.",
        "",
        "6. Limites et reproduction",
        "Siemens sert de comparateur, pas de mesure indépendante des pertes planaires.",
        "La densité et le débit pendant le balayage sont reconstruits à partir d’images",
        "déjà intégrées. Ni σ ni la force des groupes locaux ne sont calibrés physiquement.",
        "Le meilleur accord sur tout le crop peut masquer un écart dans un FOV. Pour la",
        "suite, fixer le réglage avant de le tester sur de nouvelles acquisitions.",
        "Les valeurs non arrondies se trouvent dans valeurs_exactes.csv.",
        "Pour régénérer les tableaux depuis le dossier code :",
        "../.venv/bin/python -m corrections.dead_time.table_dtcf_j0",
        "",
        "Contrôles et exclusions",
        *qc, "",
    ])


def main() -> None:
    datasets = study_layout.discover_cycles()
    j0, first, qc, detail = [], [], [], []
    for dataset in datasets:
        day_zero, available = collect_cycle(dataset, qc)
        j0.append((dataset, day_zero))
        first.append((dataset, available))
        print(dataset.patient, dataset.cycle, "J0" if day_zero else "J0 non apparié",
              available.date if available else "aucune date", flush=True)
        for scope, case in (("J0_QSPECT", day_zero), ("premiere_appariee", available)):
            if case is None:
                continue
            for (method, field), gain in case.count_gains.items():
                detail.append([dataset.patient, dataset.cycle, scope, case.day, case.date,
                               method, "crop" if field is None else field, gain,
                               case.ctac_gains[method] if field is None else None])
            for field, gain in case.native.items():
                detail.append([dataset.patient, dataset.cycle, scope, case.day, case.date,
                               "siemens_native", field, gain, None])
    if not any(case for _, case in first):
        raise ValueError("Aucune acquisition appariée.")
    out = figure_layout.analysis_dir(line.__file__) / "comparaison_methodes" / "shared" / "tableaux_j0"
    out.mkdir(parents=True, exist_ok=True)
    draw_table(j0, out / "01_gains_comptes_crop_j0.png", title="Gain de comptes sur le crop à J0")
    draw_table(first, out / "02_gains_comptes_crop_premiere_acquisition.png",
               title="Gain de comptes à la première acquisition appariée")
    for i in (1, 2, 3):
        draw_table(j0, out / f"03_fov{i}_gains_comptes_j0.png",
                   title=f"Gain de comptes dans le FOV {i} à J0", field=i)
    if any(case and any(np.isfinite(value) for value in case.ctac_gains.values()) for _, case in j0):
        draw_table(j0, out / "04_gain_activite_ctac_j0.png", activity=True,
                   title="Gain d’activité après CTAC à J0")
    with (out / "valeurs_exactes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["patient", "cycle", "selection", "jour_qspect", "date", "methode",
                         "support", "gain_comptes_pct", "gain_activite_ctac_pct"])
        writer.writerows(detail)
    (out / "methodologie.txt").write_text(methodology(qc), encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    main()
