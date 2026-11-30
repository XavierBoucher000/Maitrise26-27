"""Export technical DICOM metadata for every acquired timepoint."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re

import numpy as np
import pydicom

from core import study_layout
from core.project_paths import PROJECT_ROOT

FIG_ROOT = PROJECT_ROOT / "fig" / "quality_control" / "metadonné"
CT_GUIDE_PATH = FIG_ROOT / "shared" / "ct_series_guide.txt"

# Narrow technical allowlist: no PatientName, PatientID, free-text comments,
# private binary fields, RT contours or image pixels in the new exports.
TAGS = """
Modality ImageType SeriesDescription ProtocolName Manufacturer ManufacturerModelName
SoftwareVersions SeriesNumber InstanceNumber SOPClassUID StudyInstanceUID SeriesInstanceUID
FrameOfReferenceUID StudyDate StudyTime SeriesDate SeriesTime AcquisitionDate AcquisitionTime
AcquisitionDateTime AcquisitionDuration ContentDate ContentTime ActualFrameDuration
PatientPosition Rows Columns PixelSpacing ImagerPixelSpacing ImagePositionPatient
ImageOrientationPatient SliceThickness SpacingBetweenSlices SliceLocation ReconstructionDiameter
FieldOfViewShape FieldOfViewDimensions ZoomFactor ZoomCenter ScanLength ScanVelocity
WholeBodyTechnique TableTraverse TableHeight DataCollectionCenterPatient
ReconstructionTargetCenterPatient RadialPosition CenterOfRotationOffset
CollimatorGridName CollimatorType FocalDistance NumberOfFrames NumberOfDetectors
NumberOfEnergyWindows EnergyWindowName EnergyWindowLowerLimit EnergyWindowUpperLimit
EnergyWindowVector DetectorVector AngularViewVector RotationVector
NumberOfFramesInRotation AngularStep ScanArc StartAngle RotationDirection
CountsAccumulated CountRate AcquisitionTerminationCondition CorrectedImage ProcessingFunction
ConvolutionKernel KVP Exposure XRayTubeCurrent RescaleSlope RescaleIntercept RescaleType
Units DecayCorrection DecayFactor ScatterCorrectionMethod AttenuationCorrectionMethod
ReconstructionMethod SeriesType RadiopharmaceuticalStartDateTime RadiopharmaceuticalStartTime
RadionuclideTotalDose RadionuclideHalfLife
""".split()
SEQUENCES = {
    "DetectorInformationSequence", "RotationInformationSequence", "EnergyWindowInformationSequence",
    "EnergyWindowRangeSequence", "RadiopharmaceuticalInformationSequence",
    "SharedFunctionalGroupsSequence", "PixelMeasuresSequence", "PlanePositionSequence",
    "PlaneOrientationSequence",
}
GEOMETRY_KEYS = (
    "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "TableTraverse",
    "TableHeight", "ScanLength", "ScanVelocity",
)
KEY_GROUPS = ("planar_WB", "QSPECT", "TOMO_1", "TOMO_2", "TOMO_3",
              "SPECT_reconstruit", "CT", "ACCT", "ACCT_transforme")
DAY = re.compile(r"\bWB[ ._]+QSPECT[ ._]+Day\s*(\d+)\b", re.I)


@dataclass(frozen=True)
class Series:
    files: tuple[Path, ...]
    header: pydicom.dataset.Dataset | None
    description: str
    kind: str
    acquisition_date: str
    date_source: str
    expected: int | None
    day: int | None

    @property
    def multiframe_count(self) -> int | None:
        if len(self.files) != 1 or self.header is None:
            return None
        frames = int(self.header.get("NumberOfFrames") or 1)
        return frames if frames > 1 else None

    @property
    def count(self) -> str:
        if (frames := self.multiframe_count) is not None:
            expected = self.expected if self.expected is not None else "?"
            return f"1 fichier multitrames ({frames} trames; annoncé {expected})"
        return f"{len(self.files)}/{self.expected if self.expected is not None else '?'}"

    @property
    def status(self) -> str:
        if self.header is None:
            return "aucun en-tête lisible"
        if self.expected is None:
            return "nombre attendu non renseigné"
        if self.multiframe_count is not None:
            if self.expected in (1, self.multiframe_count):
                return "complet selon l’export"
            return "nombre de trames différent de l’export"
        return "complet selon l’export" if len(self.files) == self.expected else "nombre de fichiers différent de l’export"


def format_date(value: object) -> str | None:
    token = str(value or "").strip().replace("-", "")[:8]
    if not re.fullmatch(r"\d{8}", token):
        return None
    try:
        return date.fromisoformat(token).isoformat()
    except ValueError:
        return None


def acquisition_date(header: pydicom.dataset.Dataset | None, folder: Path) -> tuple[str, str]:
    if header is not None:
        for key in ("AcquisitionDateTime", "AcquisitionDate", "SeriesDate", "StudyDate"):
            if (day := format_date(header.get(key))) is not None:
                return day, key
    stamp = re.search(r"_(\d{4}-\d{2}-\d{2})_", folder.name)
    if stamp and (day := format_date(stamp[1])) is not None:
        return day, "nom de l’export"
    return "date_inconnue", "aucune"


def series_kind(modality: str, description: str) -> str:
    desc = " ".join(description.upper().split())
    if modality == "NM":
        if desc == "WB RAPIDE":
            return "planar_WB"
        if (match := re.fullmatch(r"(?:TRIPLE TOMO|TOMO WB)-SCAN\s*(\d+)", desc)):
            return f"TOMO_{match[1]}"
        if desc.startswith("SPECT"):
            return "SPECT_reconstruit"
    if modality == "PT" and re.fullmatch(r"WB QSPECT DAY\s*\d+", desc):
        return "QSPECT"
    if modality == "CT":
        if desc.startswith("ACCT [TRANSFORMED OBJECT]"):
            return "ACCT_transforme"
        if desc.startswith("ACCT [RESAMPLED]"):
            return "ACCT_reechantillonne"
        if desc == "ACCT":
            return "ACCT"
        if desc == "CT":
            return "CT"
    return f"autre_{modality or 'inconnu'}"


def scan_series(cycle: study_layout.CycleDataset) -> list[Series]:
    output = []
    for root in sorted({cycle.planar_dir, cycle.qspect_dir}):
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            files = tuple(sorted(folder.glob("*.dcm")))
            declared = re.search(r"_n(\d+)__", folder.name)
            header = None
            for path in files:
                try:
                    header = pydicom.dcmread(path, stop_before_pixels=True, force=True,
                                             specific_tags=TAGS + sorted(SEQUENCES) + ["ImageComments"])
                    if header.get("Modality"):
                        break
                    header = None
                except (OSError, ValueError):
                    continue
            guessed = DAY.search(folder.name.replace("_", " "))
            if header is None and not declared:
                continue
            modality = str(header.get("Modality", "")) if header is not None else ""
            description = str(header.get("SeriesDescription", "")) if header is not None else ""
            if header is None and guessed:
                modality, description = "PT", f"WB QSPECT Day{guessed[1]}"
            elif not description:
                description = "(description non disponible)"
            day, source = acquisition_date(header, folder)
            label = DAY.search(description)
            output.append(Series(
                files, header, description, series_kind(modality, description), day, source,
                int(declared[1]) if declared else None, int(label[1]) if label else None,
            ))
    return output


def value_text(element: pydicom.dataelem.DataElement) -> str:
    value = element.value
    if value is None or isinstance(value, str) and not value.strip():
        return "vide"
    return str(list(value)) if isinstance(value, pydicom.multival.MultiValue) else str(value)


def technical_dump(header: pydicom.dataset.Dataset, indent: str = "") -> list[str]:
    lines = []
    for element in header:
        key = element.keyword
        if key in SEQUENCES:
            lines.append(f"{indent}{element.tag} {key}: {len(element.value)} élément(s)")
            for i, item in enumerate(element.value, 1):
                lines.append(f"{indent}  Élément {i}")
                lines.extend(technical_dump(item, indent + "    "))
        elif key in TAGS:
            lines.append(f"{indent}{element.tag} {key}: {value_text(element)}")
    return lines


def volumetric_geometry(series: Series) -> list[str]:
    """Read slice coordinates, including endpoints, without decoding pixels."""
    if len(series.files) < 2 or series.header is None or series.kind.startswith("autre"):
        return []
    fields = ["InstanceNumber", "ImagePositionPatient", "ImageOrientationPatient"]
    coords = []
    for path in series.files:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True, specific_tags=fields)
        if ds.get("ImagePositionPatient") is not None:
            coords.append((ds.get("InstanceNumber"), np.asarray(ds.ImagePositionPatient, dtype=float)))
    h = series.header
    if not coords or not all(h.get(key) is not None for key in ("ImageOrientationPatient", "PixelSpacing", "Rows", "Columns")):
        return ["", f"Coordonnées de coupe exploitables : {len(coords)}/{len(series.files)}; centre 3D indisponible."]
    io = np.asarray(h.ImageOrientationPatient, dtype=float)
    normal = np.cross(io[:3], io[3:])
    coords.sort(key=lambda item: float(item[1] @ normal))
    p0, p1 = coords[0][1], coords[-1][1]
    bounds_center = ((p0 + p1) / 2 + io[:3] * (int(h.Columns) - 1) * float(h.PixelSpacing[1]) / 2
                     + io[3:] * (int(h.Rows) - 1) * float(h.PixelSpacing[0]) / 2)
    table = ["", f"Coordonnées de coupe : {len(coords)}/{len(series.files)}.",
             f"Centre du volume disponible (DICOM X,Y,Z en mm) : {np.round(bounds_center, 3).tolist()}",
             "Instance   X premier voxel (mm)   Y (mm)       Z (mm)"]
    table.extend(f"{str(n):>8}   {v[0]:>10.4f}             {v[1]:>10.4f}   {v[2]:>10.4f}" for n, v in coords)
    return table


def save_series(path: Path, series: Series) -> None:
    lines = [series.description, f"Date : {series.acquisition_date} ({series.date_source})",
             f"Contenu DICOM : {series.count} — {series.status}"]
    h = series.header
    if h is not None:
        lines.extend(["", "Champs géométriques de premier niveau :"])
        lines.extend(f"  {name}: {h.get(name) if h.get(name) is not None else 'non renseigné'}"
                     for name in GEOMETRY_KEYS)
        comments = str(h.get("ImageComments", ""))
        for key in ("DTCF", "WSC", "Tp"):
            pattern = rf"(?:^|\\){key}:\s*([0-9.eE+-]+(?:\\[0-9.eE+-]+)*)"
            if (match := re.search(pattern, comments, re.I)) is not None:
                lines.append(f"ImageComments — {key}: {match[1]}")
        lines.extend(["", "En-tête technique représentatif (champs et séquences sélectionnés) :"])
        lines.extend(technical_dump(h))
        lines.extend(volumetric_geometry(series))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_timepoint(folder: Path, records: list[Series]) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    order = {kind: i for i, kind in enumerate(KEY_GROUPS)}
    records = sorted(records, key=lambda s: (order.get(s.kind, len(order)), s.kind, s.description))
    counts = {kind: [record for record in records if record.kind == kind] for kind in KEY_GROUPS}
    missing = [kind for kind, records in counts.items() if not any(r.header is not None for r in records)]
    review = [kind for kind, records in counts.items()
              if sum(r.header is not None for r in records) > 1]
    index = [folder.name,
             "Types sans en-tête lisible : " + (", ".join(missing) or "aucun"),
             "Types avec plusieurs séries lisibles : " + (", ".join(review) or "aucun"),
             "Les alternatives et les exports vides sont listés séparément; aucun doublon n'est supprimé.",
             ""]
    for i, series in enumerate(records, 1):
        filename = f"{i:02d}_{series.kind}.txt"
        index.append(f"{filename} | {series.description} | {series.count} | {series.status}")
        save_series(folder / filename, series)
    (folder / "00_index.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    return f"{folder.name} | {len(records)} série(s) | manquant : {', '.join(missing) or 'aucun'}"


def process_cycle(cycle: study_layout.CycleDataset, output_root: Path) -> list[str]:
    out_dir = output_root / cycle.patient / cycle.cycle
    by_date: dict[str, list[Series]] = defaultdict(list)
    for series in scan_series(cycle):
        by_date[series.acquisition_date].append(series)
    summaries = []
    for when, records in sorted(by_date.items()):
        day_labels = {record.day for record in records if record.day is not None}
        is_imaging = any(record.kind in KEY_GROUPS for record in records)
        if not is_imaging or when == "date_inconnue":
            save_timepoint(out_dir / "autres_series" / when, records)
            continue
        day = f"J{next(iter(day_labels))}" if len(day_labels) == 1 else (
            "jour_ambigu" if day_labels else "jour_non_etiquete"
        )
        summaries.append(save_timepoint(out_dir / f"{day}_{when}", records))
    out_dir.mkdir(parents=True, exist_ok=True)
    index = [f"{cycle.patient.upper()} — {cycle.cycle}", "",
             "Inventaire technique par acquisition. Les anciens fichiers au niveau de ce dossier",
             "sont des exemples historiques : consulter dorénavant les sous-dossiers J… et leur 00_index.txt.",
             "Les dates sans acquisition principale sont séparées dans autres_series/.",
             "J est lu dans le nom de série Q/SPECT, pas déduit du rang chronologique.", "", *summaries]
    (out_dir / "README.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    return summaries


def write_ct_series_guide(output_path: Path = CT_GUIDE_PATH) -> Path:
    """Write a durable summary of the CT-family objects used in this project."""
    lines = [
        "Guide des séries CT du projet Lu-177",
        "====================================",
        "",
        "1. Topogram / localizer",
        "  Image de repérage utilisée pour planifier l'étendue du CT.",
        "  Ce n'est ni un volume anatomique 3D ni une carte d'atténuation.",
        "  Elle n'est pas utilisée dans le pipeline de correction planaire.",
        "",
        "2. CT",
        "  Reconstruction CT anatomique originale, généralement en matrice 512 x 512.",
        "  Les pixels sont convertis en HU avec RescaleSlope et RescaleIntercept.",
        "  Elle conserve la meilleure résolution anatomique, mais n'est pas directement",
        "  dans la matrice du Q/SPECT.",
        "",
        "3. ACCT",
        "  Reconstruction CT préparée par Siemens pour la correction d'atténuation.",
        "  Elle demeure souvent dans une grille CT, par exemple 224 coupes de 512 x 512.",
        "  Elle peut servir de repli lorsque l'objet transformé est absent, mais nécessite",
        "  alors un rééchantillonnage explicite vers la géométrie NM.",
        "",
        "4. ACCT [Transformed Object]",
        "  Objet CT/AC recalé et rééchantillonné dans la grille NM/Q/SPECT.",
        "  Il partage normalement le FrameOfReferenceUID, la matrice 128 x 128,",
        "  l'espacement d'environ 4,7952 mm et le nombre de coupes du Q/SPECT.",
        "  C'est l'objet prioritaire du pipeline, car sa géométrie correspond déjà au",
        "  volume Q/SPECT utilisé comme référence.",
        "  Dans les exports examinés, RescaleSlope=1 et RescaleIntercept=-1024 donnent",
        "  des valeurs de type HU. Il ne faut donc pas présumer que les pixels exportés",
        "  sont directement des coefficients mu_208 en cm^-1 sans validation additionnelle.",
        "",
        "5. ACCT [Resampled]",
        "  Objet intermédiaire rééchantillonné rencontré dans certains examens.",
        "  Sa couverture peut différer de celle du Q/SPECT, par exemple 81 coupes.",
        "  Il n'est pas choisi lorsque ACCT [Transformed Object] est disponible.",
        "",
        "6. Patient Protocol",
        "  Objet de protocole ou de planification, pas un volume CT quantitatif destiné",
        "  à la correction d'atténuation.",
        "",
        "Ordre de sélection du pipeline",
        "  1) ACCT [Transformed Object]",
        "  2) ACCT original comme repli",
        "  3) autre CT compatible seulement après vérification de la géométrie",
        "",
        "Disponibilité",
        "  Voir le README global et les index par date, régénérés depuis les exports actuels.",
        "",
        "Portée",
        "  Le CT sert au développement, à la compréhension de l'atténuation et à la",
        "  validation. Il ne doit pas être une entrée du modèle planaire final sans CT.",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=study_layout.DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=FIG_ROOT)
    args = parser.parse_args()
    cycles = study_layout.discover_cycles(args.data_dir)
    if not cycles:
        raise ValueError("Aucun cycle dans le dossier de données.")
    write_ct_series_guide(args.output_dir / "shared" / CT_GUIDE_PATH.name)
    lines = ["Métadonnées techniques DICOM par acquisition",
             "Patient / cycle / Jx_AAAA-MM-JJ / 00_index.txt et fichiers par série.",
             "Aucun pixel n'est lu. Champs personnels et blocs privés exclus de ces nouveaux relevés.",
             "Dates : acquisition, sinon série, étude, puis nom du dossier.",
             "Les jours Jx viennent des séries Q/SPECT; un jour non documenté n'est pas inventé.", ""]
    total = 0
    for cycle in cycles:
        summaries = process_cycle(cycle, args.output_dir)
        total += len(summaries)
        lines.extend([f"{cycle.patient.upper()} / {cycle.cycle} — {len(summaries)} timepoints", *summaries, ""])
        print(f"{cycle.patient}/{cycle.cycle}: {len(summaries)} timepoints", flush=True)
    lines.append(f"Total : {total} timepoints dans {len(cycles)} cycles.")
    (args.output_dir / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
