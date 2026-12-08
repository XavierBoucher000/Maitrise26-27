"""Audit each density DTCF against the logged and applied Siemens FOV factors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core import figure_layout, planar_processing, study_layout
from corrections.dead_time import dtcf_densite_empreinte as line
from corrections.dead_time import dtcf_densite_groupes as groups
from corrections.dead_time.compare_density_methods import SIGMAS, make_images, matched_crop
from corrections.dead_time.density_regional_metrics import measure_regions


FIELDS = (1, 2, 3, None)
LABELS = {
    "global": "Global par tête (comparateur)",
    "empreinte": "Empreinte entière",
    **{name: f"Gaussienne σ = {sigma:g} cm" for name, sigma in SIGMAS.items()},
    "groupes": "Groupes locaux 6 cm",
    "groupes_12": "Groupes locaux 12 cm",
}


@dataclass
class Audit:
    patient: str
    cycle: str
    label: str
    date: str
    native: dict[int, float]
    applied: dict[int | None, float]
    methods: dict[str, dict[int | None, float]]

    def delta(self, method: str, field: int | None, *, against_applied: bool = False) -> float:
        reference = self.applied[field] if against_applied or field is None else self.native[field]
        return 100 * (self.methods[method][field] - reference)


def collect_cycle(dataset: study_layout.CycleDataset) -> tuple[list[Audit], list[str]]:
    rows, qc = line.analyze_cycle(
        dataset.planar_dir, dataset.qspect_dir, dataset.patient, dataset.cycle,
        aperture_mm=planar_processing.DETECTOR_LONGITUDINAL_FOV_MM,
        tau_us=planar_processing.DEAD_TIME_TAU_US, offset_mm=0,
    )
    result = []
    for row in rows:
        if "reference" not in row:
            continue
        images = make_images(row)
        images["groupes_12"] = groups.compare_scan(row, 120, 0.5)[0]
        support = matched_crop(row, images)
        if support is None:
            qc.append(f"{row['label']} : Siemens ne couvre pas tout le crop.")
            continue
        observed, cropped, first = support
        ref = row["reference"]
        native = {int(region["fov"].scan_index): float(factor)
                  for region, factor in zip(ref["mapped_fovs"], ref["dtcf_values"], strict=True)}
        if set(native) != {1, 2, 3}:
            qc.append(f"{row['label']} : trois DTCF Siemens n’ont pas pu être identifiés.")
            continue
        records, _ = measure_regions(observed, cropped, ref, first, None, None, 1.0)
        factors: dict[str, dict[int | None, float]] = {method: {} for method in cropped}
        for record in records:
            factor = 1 + record["gain_comptes_pct"] / 100
            factors[record["methode"]][record["fov"]] = float(factor)
        if any(not np.all(np.isfinite(list(by_fov.values()))) for by_fov in factors.values()):
            qc.append(f"{row['label']} : comptes de référence nuls dans un FOV.")
            continue
        applied = factors.pop("siemens")
        # The applied total equals the mean of native factors, weighted by the
        # observed counts assigned to each FOV, when overlaps close properly.
        observed_per_fov = {record["fov"]: record["comptes_sans_dtcf"]
                            for record in records if record["methode"] == "siemens"}
        check = sum(native[field] * observed_per_fov[field] for field in native)
        if not np.isclose(check, applied[None] * observed_per_fov[None], rtol=1e-12, atol=1e-8):
            raise ValueError(f"Le total Siemens ne ferme pas après partage des FOV : {row['label']}")
        result.append(Audit(dataset.patient, dataset.cycle, row["label"], str(row["date"]),
                            native, applied, factors))
    return result, qc


def fmt(value: float, decimals: int, *, signed: bool = False) -> str:
    if abs(value) < 0.5 * 10 ** -decimals:
        value = 0.0
    if signed and value != 0:
        return f"{value:+.{decimals}f}".replace(".", ",").replace("-", "−")
    return f"{value:.{decimals}f}".replace(".", ",")


HEADER = ("Méthode", "FOV 1", "FOV 2", "FOV 3", "Crop entier")
AUDIT_WIDTHS = (29, 25, 25, 25, 25)


def fmt_gap(value: float, *, signed: bool = False) -> str:
    return fmt(value, 3, signed=signed) + " pt %"


def fmt_gain(factor: float) -> str:
    return fmt(100 * (factor - 1), 3) + " %"


def table_row(*cells: str) -> str:
    return "| " + " | ".join(cells) + " |"


def aligned_table(rows: list[tuple[str, ...]], *, left_first: bool = False,
                  min_widths: tuple[int, ...] | None = None) -> list[str]:
    """Pad Markdown cells, also aligning their separators in plain text."""
    minimum = min_widths if min_widths is not None else (4,) * len(rows[0])
    widths = [max(4, w, *(len(cell) for cell in column))
              for w, column in zip(minimum, zip(*rows, strict=True), strict=True)]

    def padded(row: tuple[str, ...]) -> str:
        return table_row(*(cell.ljust(width) if left_first and i == 0 else cell.rjust(width)
                           for i, (cell, width) in enumerate(zip(row, widths, strict=True))))

    separator = tuple(":" + "-" * (w - 1) if left_first and i == 0 else "-" * (w - 1) + ":"
                      for i, w in enumerate(widths))
    return [padded(rows[0]), padded(separator), *(padded(row) for row in rows[1:])]


def report(audits: list[Audit], exclusions: list[str]) -> str:
    lines = [
        "# Reproduction des DTCF Siemens par FOV",
        "",
        f"{len(audits)} acquisitions appariées, {len({(a.patient, a.cycle) for a in audits})} cycles.",
        "",
        "Le DTCF effectif est le rapport des comptes corrigés aux comptes sans DTCF, après TEW",
        "et GM pixel, sur le même support. Une rangée couverte par k champs contribue pour 1/k",
        "à chacun. Pour les trois FOV, la référence principale est le facteur Siemens d’origine.",
        "Sur le crop entier, la référence est le DTCF effectif de la carte Siemens appliquée.",
        "On n’utilise pas la moyenne simple des trois facteurs. Pas de CTAC dans cet audit.",
        "",
        "Un écart positif indique une correction plus grande. Écart (points de %) =",
        "100 × (DTCF effectif − DTCF Siemens). Les moyennes donnent le même poids à chaque",
        "acquisition. Les groupes locaux 6 et 12 cm utilisent la force 0,5.",
        "",
    ]
    for title, absolute, against_applied in [
        ("Écart absolu moyen vs Siemens d’origine (points de %)", True, False),
        ("Écart signé moyen vs Siemens d’origine (points de %)", False, False),
        ("Écart absolu moyen vs la carte Siemens appliquée (points de %)", True, True),
    ]:
        lines.extend([f"## {title}", ""])
        rows = [HEADER]
        for method, label in LABELS.items():
            delta = np.array([[a.delta(method, field, against_applied=against_applied)
                               for field in FIELDS] for a in audits])
            means = (np.abs(delta) if absolute else delta).mean(axis=0)
            rows.append((label, *(fmt_gap(x, signed=not absolute) for x in means)))
        lines.extend(aligned_table(rows, left_first=True, min_widths=AUDIT_WIDTHS))
        lines.append("")
    lines.extend([
        "## Détail par acquisition",
        "",
        "Chaque cellule présente le gain de comptes en % (100 × (DTCF − 1)) et, entre parenthèses,",
        "l’écart signé en points de pourcentage (pt %) vs Siemens d’origine (vs le Siemens appliqué sur le crop entier).",
        "",
    ])
    for a in audits:
        lines.extend([
            f"### {a.patient.upper()} {a.cycle[:7]}, {a.label} ({a.date})",
            "",
        ])
        rows = [
            HEADER,
            ("Siemens d’origine", *(fmt_gain(a.native[f]) for f in FIELDS[:3]), "non défini"),
            ("Siemens appliqué", *(fmt_gain(a.applied[f]) for f in FIELDS)),
        ]
        for method, label in LABELS.items():
            rows.append((label, *(f"{fmt_gain(a.methods[method][f])} "
                                   f"({fmt_gap(a.delta(method, f), signed=True)})"
                                   for f in FIELDS)))
        lines.extend(aligned_table(rows, left_first=True, min_widths=AUDIT_WIDTHS))
        lines.append("")
    if exclusions:
        lines.extend(["## Contrôles et exclusions", "", *(f"- {msg}" for msg in exclusions), ""])
    return "\n".join(lines)


def main() -> None:
    audits, exclusions = [], []
    for dataset in study_layout.discover_cycles():
        cycle, qc = collect_cycle(dataset)
        audits.extend(cycle)
        exclusions.extend(f"{dataset.patient.upper()} {dataset.cycle[:7]} : {msg}" for msg in qc)
    if not audits:
        raise ValueError("Aucune acquisition appariée avec des facteurs Siemens utilisables.")
    out: Path = figure_layout.analysis_dir(line.__file__) / "comparaison_methodes" / "shared"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "tableau_reproduction_dtcf_par_fov.md"
    path.write_text(report(audits, exclusions), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
