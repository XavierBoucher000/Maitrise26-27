"""Paired sensitivity comparison without and with FOV-specific Q/SPECT DTCFs.

Only one element changes between scenarios: the row-wise FOV DTCF previously
mapped onto the planar image.  Primary TEW counts and pixel-wise geometric mean
are used because the Siemens DTCF is intended for primary counts.  Urine uses
the complete planar image (rows outside the SPECT coverage remain unchanged),
whereas Q/SPECT uses the matched longitudinal crop.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from core import figure_layout
from core.project_paths import FIG_ROOT
from models import patient_sensitivity_qspect_slopes as slopes


DEFAULT_MASTER_TABLE = slopes.DEFAULT_MASTER_TABLE
DEFAULT_OUTPUT_DIR = figure_layout.shared_dir(__file__)
FOV_MAP_ROOT = (
    FIG_ROOT / "corrections" / "dead_time" / "planar_fov_dtcf_map"
)

TARGETS = {
    "urine": {
        "label": "Urine — image complète",
        "support": "full",
    },
    "qspect": {
        "label": "Q/SPECT — crop",
        "support": "crop",
    },
}


def _float(row: Mapping[str, Any], field: str) -> float:
    value = float(row[field])
    if not np.isfinite(value):
        raise ValueError(f"Valeur non finie pour {field}: {row[field]!r}")
    return value


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_fov_correction_rows(
    root: Path = FOV_MAP_ROOT,
) -> dict[tuple[str, str, str], dict[str, float]]:
    """Load crop and full-image effective factors from per-cycle FOV outputs."""
    output: dict[tuple[str, str, str], dict[str, float]] = {}
    for table in sorted(Path(root).glob("p*/20*__Studies/dtcf_count_correction_table.csv")):
        patient_id = table.parent.parent.name
        cycle_id = table.parent.name
        for row in _read_csv(table):
            crop_observed = _float(row, "observed_primary_counts")
            crop_corrected = _float(row, "corrected_primary_counts")
            output[(patient_id, cycle_id, str(row["timepoint"]))] = {
                "crop_observed_primary_counts": crop_observed,
                "crop_corrected_primary_counts": crop_corrected,
                "crop_effective_dtcf": _float(row, "effective_count_dtcf"),
                "crop_count_increase_percent": _float(
                    row, "count_increase_percent"
                ),
            }
    return output


def add_fov_correction_factors(
    rows: Sequence[Mapping[str, Any]],
    correction_rows: Mapping[tuple[str, str, str], Mapping[str, float]],
    *,
    support: str,
) -> list[dict[str, Any]]:
    """Join spatial DTCF factors while preserving all original observations."""
    if support not in ("crop", "full"):
        raise ValueError(f"Support inconnu: {support}")
    output: list[dict[str, Any]] = []
    for source in rows:
        key = (
            str(source["patient_id"]),
            str(source["cycle_id"]),
            str(source["timepoint"]),
        )
        correction = correction_rows.get(key)
        row = dict(source)
        row["fov_dtcf_available"] = correction is not None
        if correction is None:
            output.append(row)
            continue

        crop_counts = _float(row, "counts_crop_primary_tew_gm_counts")
        mapped_crop_counts = float(correction["crop_observed_primary_counts"])
        if not np.isclose(crop_counts, mapped_crop_counts, rtol=1e-9, atol=1e-6):
            raise ValueError(
                "Les comptes TEW du crop ne concordent pas avec la cartographie FOV "
                f"pour {key}: {crop_counts} vs {mapped_crop_counts}"
            )
        crop_gain = (
            float(correction["crop_corrected_primary_counts"])
            - mapped_crop_counts
        )
        if support == "crop":
            observed_counts = crop_counts
            corrected_counts = crop_counts + crop_gain
        else:
            observed_counts = _float(row, "counts_full_primary_tew_gm_counts")
            corrected_counts = observed_counts + crop_gain
        if observed_counts <= 0.0:
            raise ValueError(f"Comptes primaires non positifs pour {key}")
        row.update(
            {
                "fov_dtcf_support": support,
                "observed_primary_counts": observed_counts,
                "corrected_primary_counts": corrected_counts,
                "effective_fov_dtcf": corrected_counts / observed_counts,
                "count_increase_percent": 100.0
                * (corrected_counts / observed_counts - 1.0),
            }
        )
        output.append(row)
    return output


def _first_three_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for source in rows:
        key = (str(source["patient_id"]), str(source["cycle_id"]))
        grouped.setdefault(key, []).append(dict(source))
    for key in grouped:
        grouped[key].sort(key=lambda row: _float(row, "planar_day"))
        grouped[key] = grouped[key][:3]
    return grouped


def fit_paired_cycles(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str,
    support: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fit the same three points without and with the spatial FOV correction."""
    metrics: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    qc: list[dict[str, Any]] = []
    grouped = _first_three_rows(rows)
    ordered = sorted(
        grouped.items(),
        key=lambda item: figure_layout.patient_cycle_sort_key(*item[0]),
    )
    for (patient_id, cycle_id), cycle_rows in ordered:
        labels = [str(row["timepoint"]) for row in cycle_rows]
        missing = [
            str(row["timepoint"])
            for row in cycle_rows
            if not bool(row.get("fov_dtcf_available", False))
        ]
        if len(cycle_rows) < 3 or missing:
            qc.append(
                {
                    "target": target,
                    "patient_id": patient_id,
                    "cycle_id": cycle_id,
                    "status": "excluded_incomplete_first_three",
                    "first_timepoints": ";".join(labels),
                    "missing_fov_dtcf_timepoints": ";".join(missing),
                }
            )
            continue
        activity = np.asarray(
            [_float(row, "reference_activity_mbq") for row in cycle_rows],
            dtype=float,
        )
        duration = np.asarray(
            [_float(row, "actual_frame_duration_s") for row in cycle_rows],
            dtype=float,
        )
        observed_rate = np.asarray(
            [_float(row, "observed_primary_counts") for row in cycle_rows],
            dtype=float,
        ) / duration
        corrected_rate = np.asarray(
            [_float(row, "corrected_primary_counts") for row in cycle_rows],
            dtype=float,
        ) / duration
        scenario_results: dict[str, dict[str, float]] = {}
        for scenario, rate in (
            ("without_fov_dtcf", observed_rate),
            ("with_fov_dtcf", corrected_rate),
        ):
            fit = slopes.linear_sensitivity_fit(
                activity, rate, fit_method="free_intercept"
            )
            scenario_results[scenario] = fit
            metrics.append(
                {
                    "target": target,
                    "target_label": TARGETS[target]["label"],
                    "patient_id": patient_id,
                    "cycle_id": cycle_id,
                    "support": support,
                    "scenario": scenario,
                    "number_of_points": 3,
                    "timepoints": ";".join(labels),
                    "slope_cps_per_mbq": fit["slope_cps_per_mbq"],
                    "intercept_cps": fit["intercept_cps"],
                    "r_squared": fit["r_squared"],
                    "mare_activity_percent": fit["mare_activity_percent"],
                    "bias_activity_percent": fit["bias_activity_percent"],
                    "mean_effective_fov_dtcf": float(
                        np.mean(
                            [_float(row, "effective_fov_dtcf") for row in cycle_rows]
                        )
                    ),
                    "maximum_count_increase_percent": float(
                        np.max(
                            [_float(row, "count_increase_percent") for row in cycle_rows]
                        )
                    ),
                }
            )
            slope = float(fit["slope_cps_per_mbq"])
            intercept = float(fit["intercept_cps"])
            for row, truth, point_rate in zip(cycle_rows, activity, rate):
                predicted = (float(point_rate) - intercept) / slope
                relative_error = 100.0 * (predicted / float(truth) - 1.0)
                predictions.append(
                    {
                        "target": target,
                        "patient_id": patient_id,
                        "cycle_id": cycle_id,
                        "support": support,
                        "scenario": scenario,
                        "timepoint": row["timepoint"],
                        "planar_day": row["planar_day"],
                        "reference_activity_mbq": truth,
                        "analysis_rate_cps": point_rate,
                        "predicted_activity_mbq": predicted,
                        "relative_error_percent": relative_error,
                        "absolute_error_percent": abs(relative_error),
                        "effective_fov_dtcf": row["effective_fov_dtcf"],
                    }
                )
        without = scenario_results["without_fov_dtcf"]
        with_dtcf = scenario_results["with_fov_dtcf"]
        qc.append(
            {
                "target": target,
                "patient_id": patient_id,
                "cycle_id": cycle_id,
                "status": "included",
                "first_timepoints": ";".join(labels),
                "missing_fov_dtcf_timepoints": "",
                "mare_without_percent": without["mare_activity_percent"],
                "mare_with_percent": with_dtcf["mare_activity_percent"],
                "mare_improvement_percentage_points": (
                    float(without["mare_activity_percent"])
                    - float(with_dtcf["mare_activity_percent"])
                ),
            }
        )
    return metrics, predictions, qc


def summarize_metrics(
    metrics: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, Mapping[str, Any]]] = {}
    for row in metrics:
        key = (str(row["target"]), str(row["patient_id"]), str(row["cycle_id"]))
        grouped.setdefault(key, {})[str(row["scenario"])] = row
    output = []
    for (target, patient_id, cycle_id), scenarios in sorted(
        grouped.items(),
        key=lambda item: (
            0 if item[0][0] == "urine" else 1,
            figure_layout.patient_cycle_sort_key(item[0][1], item[0][2]),
        ),
    ):
        without = scenarios["without_fov_dtcf"]
        with_dtcf = scenarios["with_fov_dtcf"]
        output.append(
            {
                "target": target,
                "target_label": without["target_label"],
                "patient_id": patient_id,
                "cycle_id": cycle_id,
                "support": without["support"],
                "timepoints": without["timepoints"],
                "slope_without_cps_per_mbq": without["slope_cps_per_mbq"],
                "slope_with_cps_per_mbq": with_dtcf["slope_cps_per_mbq"],
                "slope_change_percent": 100.0
                * (
                    float(with_dtcf["slope_cps_per_mbq"])
                    / float(without["slope_cps_per_mbq"])
                    - 1.0
                ),
                "mare_without_percent": without["mare_activity_percent"],
                "mare_with_percent": with_dtcf["mare_activity_percent"],
                "mare_improvement_percentage_points": (
                    float(without["mare_activity_percent"])
                    - float(with_dtcf["mare_activity_percent"])
                ),
                "mean_effective_fov_dtcf": with_dtcf["mean_effective_fov_dtcf"],
                "maximum_count_increase_percent": with_dtcf[
                    "maximum_count_increase_percent"
                ],
            }
        )
    return output


def _cycle_label(patient_id: str, cycle_id: str) -> str:
    month = {
        "05": "mai",
        "06": "juin",
        "07": "juil.",
        "09": "sept.",
        "10": "oct.",
    }.get(cycle_id[5:7], cycle_id[5:7])
    return f"{patient_id.upper()}\n{month}"


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_mare_before_after(
    summary: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), sharey=True)
    for axis, target in zip(axes, ("urine", "qspect")):
        rows = [row for row in summary if row["target"] == target]
        positions = np.arange(len(rows), dtype=float)
        width = 0.34
        colors = [
            slopes.CYCLE_COLORS.get(
                (str(row["patient_id"]), str(row["cycle_id"])),
                slopes.DEFAULT_CYCLE_COLOR,
            )
            for row in rows
        ]
        before = [float(row["mare_without_percent"]) for row in rows]
        after = [float(row["mare_with_percent"]) for row in rows]
        bars_before = axis.bar(
            positions - width / 2,
            before,
            width,
            color=colors,
            alpha=0.42,
            hatch="//",
            edgecolor="#333333",
            linewidth=0.8,
        )
        bars_after = axis.bar(
            positions + width / 2,
            after,
            width,
            color=colors,
            edgecolor="#333333",
            linewidth=0.8,
        )
        for bars, values in ((bars_before, before), (bars_after, after)):
            for bar, value in zip(bars, values):
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=12,
                )
        axis.set_xticks(
            positions,
            [
                _cycle_label(str(row["patient_id"]), str(row["cycle_id"]))
                for row in rows
            ],
            fontsize=13,
        )
        axis.set_title(str(TARGETS[target]["label"]), fontsize=18, weight="bold")
        axis.grid(axis="y", linestyle="--", alpha=0.25)
        axis.tick_params(axis="y", labelsize=13)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("MARE descriptive (%)", fontsize=15)
    fig.legend(
        handles=[
            Patch(
                facecolor="#777777",
                alpha=0.42,
                hatch="//",
                edgecolor="#333333",
                label="Sans DTCF par FOV",
            ),
            Patch(
                facecolor="#777777",
                edgecolor="#333333",
                label="Avec DTCF par FOV",
            ),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=13,
    )
    fig.suptitle(
        "Erreur d’activité avant et après la correction DTCF par FOV",
        fontsize=22,
        weight="bold",
    )
    fig.subplots_adjust(bottom=0.20, top=0.82, wspace=0.10)
    return _save(fig, path)


def plot_mare_improvement(
    summary: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.1), sharey=True)
    for axis, target in zip(axes, ("urine", "qspect")):
        rows = [row for row in summary if row["target"] == target]
        values = [float(row["mare_improvement_percentage_points"]) for row in rows]
        colors = [
            slopes.CYCLE_COLORS.get(
                (str(row["patient_id"]), str(row["cycle_id"])),
                slopes.DEFAULT_CYCLE_COLOR,
            )
            for row in rows
        ]
        positions = np.arange(len(rows), dtype=float)
        bars = axis.bar(positions, values, color=colors, edgecolor="#333333")
        axis.axhline(0.0, color="#333333", linewidth=1.2)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:+.2f}",
                ha="center",
                va="bottom" if value >= 0.0 else "top",
                fontsize=13,
                weight="bold",
            )
        axis.set_xticks(
            positions,
            [
                _cycle_label(str(row["patient_id"]), str(row["cycle_id"]))
                for row in rows
            ],
            fontsize=13,
        )
        axis.set_title(str(TARGETS[target]["label"]), fontsize=18, weight="bold")
        axis.grid(axis="y", linestyle="--", alpha=0.25)
        axis.tick_params(axis="y", labelsize=13)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("Réduction de la MARE (points de %)", fontsize=15)
    fig.suptitle(
        "Gain obtenu avec la correction DTCF par FOV",
        fontsize=22,
        weight="bold",
    )
    fig.subplots_adjust(bottom=0.16, top=0.82, wspace=0.10)
    return _save(fig, path)


def plot_slope_change(
    summary: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.1), sharey=True)
    for axis, target in zip(axes, ("urine", "qspect")):
        rows = [row for row in summary if row["target"] == target]
        values = [float(row["slope_change_percent"]) for row in rows]
        colors = [
            slopes.CYCLE_COLORS.get(
                (str(row["patient_id"]), str(row["cycle_id"])),
                slopes.DEFAULT_CYCLE_COLOR,
            )
            for row in rows
        ]
        positions = np.arange(len(rows), dtype=float)
        bars = axis.bar(positions, values, color=colors, edgecolor="#333333")
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:+.2f}%",
                ha="center",
                va="bottom" if value >= 0.0 else "top",
                fontsize=13,
                weight="bold",
            )
        axis.set_xticks(
            positions,
            [
                _cycle_label(str(row["patient_id"]), str(row["cycle_id"]))
                for row in rows
            ],
            fontsize=13,
        )
        axis.set_title(str(TARGETS[target]["label"]), fontsize=18, weight="bold")
        axis.axhline(0.0, color="#333333", linewidth=1.2)
        axis.grid(axis="y", linestyle="--", alpha=0.25)
        axis.tick_params(axis="y", labelsize=13)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("Variation de la pente (%)", fontsize=15)
    fig.suptitle(
        "Effet du DTCF par FOV sur la sensibilité ajustée",
        fontsize=22,
        weight="bold",
    )
    fig.subplots_adjust(bottom=0.16, top=0.82, wspace=0.10)
    return _save(fig, path)


def methodology_text() -> str:
    return """COMPARAISON APPARIEE DU DTCF PAR FOV
======================================

Question: la correction DTCF issue des trois FOV Q/SPECT ameliore-t-elle les
estimations d'activite planaire?

Comptes: primaires apres TEW, moyenne geometrique pixel par pixel.
Urine: image planaire complete; les lignes hors de la couverture Q/SPECT restent
inchangees. Q/SPECT: crop longitudinal correspondant au volume Q/SPECT.

Pour chaque cycle, les trois premiers timepoints sont conserves seulement si
leur cartographie FOV est complete. Les memes comptes observes, durees, activites
et points sont utilises avant et apres correction. La seule difference est:

    C_corrige = somme_lignes(C_observe * DTCF_ligne)

Dans un chevauchement, DTCF_ligne est la moyenne arithmetique des deux FOV.
La relation taux--activite est ajustee avec pente et intercept libres. La MARE
est descriptive, car les trois memes points servent a ajuster et a evaluer.
Une reduction positive de MARE signifie une amelioration; une valeur negative
signifie une deterioration.
"""


def run_analysis(
    master_table: Path = DEFAULT_MASTER_TABLE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    fov_map_root: Path = FOV_MAP_ROOT,
) -> dict[str, Path]:
    from models import patient_sensitivity_urine_generalized as urine

    master_rows = slopes.load_master_table(Path(master_table))
    reference_rows = {
        "qspect": slopes.prepare_qspect_reference_rows(master_rows),
        "urine": urine.prepare_urine_reference_rows(urine.load_datasets(3)),
    }
    corrections = load_fov_correction_rows(Path(fov_map_root))
    all_metrics: list[dict[str, Any]] = []
    all_predictions: list[dict[str, Any]] = []
    all_qc: list[dict[str, Any]] = []
    for target in ("urine", "qspect"):
        support = str(TARGETS[target]["support"])
        joined = add_fov_correction_factors(
            reference_rows[target], corrections, support=support
        )
        metrics, predictions, qc = fit_paired_cycles(
            joined, target=target, support=support
        )
        all_metrics.extend(metrics)
        all_predictions.extend(predictions)
        all_qc.extend(qc)
    summary = summarize_metrics(all_metrics)
    output_dir = Path(output_dir)
    outputs = {
        "metrics": _write_csv(
            output_dir / "metriques_detaillees_sans_vs_avec_dtcf_fov.csv",
            all_metrics,
        ),
        "summary": _write_csv(
            output_dir / "resume_effet_dtcf_fov.csv", summary
        ),
        "predictions": _write_csv(
            output_dir / "erreurs_par_timepoint_sans_vs_avec_dtcf_fov.csv",
            all_predictions,
        ),
        "qc": _write_csv(output_dir / "controle_cycles_dtcf_fov.csv", all_qc),
        "mare": plot_mare_before_after(
            summary, output_dir / "01_mare_sans_vs_avec_dtcf_fov.png"
        ),
        "improvement": plot_mare_improvement(
            summary, output_dir / "02_gain_mare_dtcf_fov.png"
        ),
        "slope": plot_slope_change(
            summary, output_dir / "03_variation_sensibilite_dtcf_fov.png"
        ),
    }
    methodology = output_dir / "methodologie.txt"
    methodology.write_text(methodology_text(), encoding="utf-8")
    outputs["methodology"] = methodology
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-table", type=Path, default=DEFAULT_MASTER_TABLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fov-map-root", type=Path, default=FOV_MAP_ROOT)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    outputs = run_analysis(args.master_table, args.output_dir, args.fov_map_root)
    for path in outputs.values():
        print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
