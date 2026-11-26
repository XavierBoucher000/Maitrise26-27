"""Compare planar sensitivity with and without the global dead-time factor.

The comparison changes one element only: the raw photopeak global-GM rate is
either left observed or multiplied by the acquisition-level DTCF.  Urine uses
the complete planar image, whereas Q/SPECT uses its matched longitudinal crop.
The first three paired timepoints of every cycle are fitted with a free
intercept, consistently with the current presentation analysis.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from core import figure_layout
from models import patient_sensitivity_qspect_slopes as slopes


SCENARIOS = (
    ("without_dead_time", "Sans DTCF", False),
    ("with_dead_time", "Avec DTCF global", True),
)


def _float(row: Mapping[str, Any], field: str) -> float:
    value = float(row[field])
    if not np.isfinite(value):
        raise ValueError(f"Valeur non finie pour {field}")
    return value


def photopeak_global_gm_rate(
    row: Mapping[str, Any],
    *,
    count_support: str,
    apply_dead_time: bool,
) -> float:
    """Return global-GM photopeak rate with an optional scalar DTCF."""
    if count_support not in slopes.COUNT_SUPPORTS:
        raise ValueError(f"Support inconnu: {count_support}")
    prefix = str(slopes.COUNT_SUPPORTS[count_support]["column_prefix"])
    duration = _float(row, "actual_frame_duration_s")
    if duration <= 0.0:
        raise ValueError("La durée d'acquisition doit être positive")
    ap_counts = max(_float(row, f"counts_{prefix}_photopeak_ap_counts"), 0.0)
    pa_counts = max(_float(row, f"counts_{prefix}_photopeak_pa_counts"), 0.0)
    observed_rate = math.sqrt(ap_counts * pa_counts) / duration
    if not apply_dead_time:
        return observed_rate
    dtcf = _float(row, "dead_time_dtcf")
    if dtcf < 1.0:
        raise ValueError("Le DTCF doit être supérieur ou égal à 1")
    return observed_rate * dtcf


def build_comparison_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    count_support: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build paired per-cycle metrics and pointwise predictions."""
    grouped = slopes.group_first_timepoints(rows, 3)
    metrics: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    ordered_groups = sorted(
        grouped.items(),
        key=lambda item: figure_layout.patient_cycle_sort_key(
            str(item[1][0]["patient_id"]), str(item[1][0]["cycle_id"])
        ),
    )
    for dataset_key, cycle_rows in ordered_groups:
        example = cycle_rows[0]
        activity = np.asarray(
            [_float(row, "reference_activity_mbq") for row in cycle_rows],
            dtype=float,
        )
        for scenario, scenario_label, apply_dead_time in SCENARIOS:
            rates = np.asarray(
                [
                    photopeak_global_gm_rate(
                        row,
                        count_support=count_support,
                        apply_dead_time=apply_dead_time,
                    )
                    for row in cycle_rows
                ],
                dtype=float,
            )
            fit = slopes.linear_sensitivity_fit(
                activity, rates, fit_method="free_intercept"
            )
            pointwise_sensitivity = rates / activity
            mean_sensitivity = float(np.mean(pointwise_sensitivity))
            cv = (
                100.0
                * float(np.std(pointwise_sensitivity, ddof=1))
                / mean_sensitivity
                if pointwise_sensitivity.size > 1 and mean_sensitivity != 0.0
                else math.nan
            )
            metric = {
                "dataset_key": dataset_key,
                "patient_id": example["patient_id"],
                "cycle_id": example["cycle_id"],
                "dataset_label": example["dataset_label"],
                "count_support": count_support,
                "scenario": scenario,
                "scenario_label": scenario_label,
                "number_of_points": len(cycle_rows),
                "slope_cps_per_mbq": fit["slope_cps_per_mbq"],
                "intercept_cps": fit["intercept_cps"],
                "r_squared": fit["r_squared"],
                "mare_activity_percent": fit["mare_activity_percent"],
                "bias_activity_percent": fit["bias_activity_percent"],
                "mean_pointwise_sensitivity_cps_per_mbq": mean_sensitivity,
                "pointwise_sensitivity_cv_percent": cv,
                "mean_dtcf": float(
                    np.mean([_float(row, "dead_time_dtcf") for row in cycle_rows])
                ),
                "maximum_count_loss_percent": float(
                    np.max(
                        [
                            _float(row, "dead_time_loss_percent")
                            for row in cycle_rows
                        ]
                    )
                ),
            }
            metrics.append(metric)
            slope = float(fit["slope_cps_per_mbq"])
            intercept = float(fit["intercept_cps"])
            for row, true_activity, rate in zip(cycle_rows, activity, rates):
                predicted = (rate - intercept) / slope
                relative_error = 100.0 * (predicted / true_activity - 1.0)
                observed_rate = photopeak_global_gm_rate(
                    row, count_support=count_support, apply_dead_time=False
                )
                points.append(
                    {
                        **{key: metric[key] for key in (
                            "dataset_key",
                            "patient_id",
                            "cycle_id",
                            "dataset_label",
                            "count_support",
                            "scenario",
                            "scenario_label",
                        )},
                        "timepoint": row["timepoint"],
                        "planar_day": _float(row, "planar_day"),
                        "reference_activity_mbq": true_activity,
                        "observed_rate_without_dead_time_cps": observed_rate,
                        "dead_time_dtcf": _float(row, "dead_time_dtcf"),
                        "dead_time_loss_percent": _float(
                            row, "dead_time_loss_percent"
                        ),
                        "analysis_rate_cps": rate,
                        "predicted_activity_mbq": predicted,
                        "relative_error_percent": relative_error,
                        "absolute_error_percent": abs(relative_error),
                    }
                )
    return metrics, points


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _ordered_datasets(
    metrics: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str, str]]:
    values = {
        (
            str(row["dataset_key"]),
            str(row["patient_id"]),
            str(row["cycle_id"]),
        )
        for row in metrics
    }
    return sorted(
        values,
        key=lambda item: figure_layout.patient_cycle_sort_key(item[1], item[2]),
    )


def _cycle_label(patient: str, cycle: str) -> str:
    month = cycle[5:7]
    month_label = {
        "05": "mai",
        "06": "juin",
        "07": "juil.",
        "09": "sept.",
        "10": "oct.",
    }.get(month, month)
    return f"{patient.upper()}\n{month_label}"


def plot_activity_rate_relations(
    points: Sequence[Mapping[str, Any]],
    metrics: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    reference_label: str,
) -> Path:
    datasets = _ordered_datasets(metrics)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), sharex=True, sharey=True)
    for axis, (scenario, scenario_label, _apply) in zip(axes, SCENARIOS):
        for dataset_key, patient, cycle in datasets:
            selected = [
                row
                for row in points
                if row["dataset_key"] == dataset_key and row["scenario"] == scenario
            ]
            selected.sort(key=lambda row: float(row["planar_day"]))
            metric = next(
                row
                for row in metrics
                if row["dataset_key"] == dataset_key and row["scenario"] == scenario
            )
            activity = np.asarray(
                [float(row["reference_activity_mbq"]) for row in selected]
            )
            rate = np.asarray([float(row["analysis_rate_cps"]) for row in selected])
            color = slopes.CYCLE_COLORS.get(
                (patient, cycle), slopes.DEFAULT_CYCLE_COLOR
            )
            axis.scatter(activity / 1000.0, rate / 1000.0, s=65, color=color, zorder=3)
            x_line = np.linspace(float(np.min(activity)), float(np.max(activity)), 100)
            y_line = (
                float(metric["slope_cps_per_mbq"]) * x_line
                + float(metric["intercept_cps"])
            )
            axis.plot(
                x_line / 1000.0,
                y_line / 1000.0,
                color=color,
                linewidth=2.1,
                label=_cycle_label(patient, cycle).replace("\n", " — "),
            )
        axis.set_title(scenario_label, fontsize=18, weight="bold")
        axis.set_xlabel(f"Activité {reference_label} (GBq)", fontsize=15)
        axis.tick_params(labelsize=13)
        axis.grid(True, linestyle="--", alpha=0.28)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("Taux de comptage du photopeak (kcps)", fontsize=15)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, fontsize=12)
    fig.suptitle(
        "Effet du temps mort sur la relation activité–photopeak",
        fontsize=22,
        weight="bold",
    )
    fig.subplots_adjust(bottom=0.20, top=0.84, wspace=0.10)
    return _save(fig, path)


def _plot_paired_metric(
    metrics: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    field: str,
    ylabel: str,
    title: str,
    digits: int,
) -> Path:
    datasets = _ordered_datasets(metrics)
    positions = np.arange(len(datasets), dtype=float)
    width = 0.34
    fig, axis = plt.subplots(figsize=(11.8, 6.2))
    for scenario_index, (scenario, scenario_label, _apply) in enumerate(SCENARIOS):
        values = []
        colors = []
        for dataset_key, patient, cycle in datasets:
            row = next(
                item
                for item in metrics
                if item["dataset_key"] == dataset_key and item["scenario"] == scenario
            )
            values.append(float(row[field]))
            colors.append(
                slopes.CYCLE_COLORS.get((patient, cycle), slopes.DEFAULT_CYCLE_COLOR)
            )
        offset = (-0.5 if scenario_index == 0 else 0.5) * width
        bars = axis.bar(
            positions + offset,
            values,
            width=width,
            color=colors,
            alpha=0.48 if scenario_index == 0 else 1.0,
            hatch="//" if scenario_index == 0 else None,
            edgecolor="#333333",
            linewidth=0.8,
        )
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{value:.{digits}f}",
                ha="center",
                va="bottom",
                fontsize=12,
            )
    axis.set_xticks(
        positions,
        [_cycle_label(patient, cycle) for _key, patient, cycle in datasets],
        fontsize=13,
    )
    axis.set_ylabel(ylabel, fontsize=15)
    axis.set_title(title, fontsize=22, weight="bold", pad=16)
    axis.tick_params(axis="y", labelsize=13)
    axis.grid(axis="y", linestyle="--", alpha=0.28)
    axis.legend(
        handles=[
            Patch(facecolor="#888888", alpha=0.48, hatch="//", edgecolor="#333333", label="Sans DTCF"),
            Patch(facecolor="#888888", edgecolor="#333333", label="Avec DTCF global"),
        ],
        frameon=False,
        fontsize=12,
    )
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_count_loss(
    points: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    unique: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in points:
        if row["scenario"] == "without_dead_time":
            unique[(str(row["dataset_key"]), str(row["timepoint"]))] = row
    ordered = sorted(
        unique.values(),
        key=lambda row: (
            figure_layout.patient_cycle_sort_key(
                str(row["patient_id"]), str(row["cycle_id"])
            ),
            float(row["planar_day"]),
        ),
    )
    positions = np.arange(len(ordered), dtype=float)
    colors = [
        slopes.CYCLE_COLORS.get(
            (str(row["patient_id"]), str(row["cycle_id"])),
            slopes.DEFAULT_CYCLE_COLOR,
        )
        for row in ordered
    ]
    values = [float(row["dead_time_loss_percent"]) for row in ordered]
    labels = [
        (
            f"{_cycle_label(str(row['patient_id']), str(row['cycle_id'])).replace(chr(10), ' ')}"
            f"\n{row['timepoint']}"
        )
        for row in ordered
    ]
    fig, axis = plt.subplots(figsize=(13.5, 5.8))
    bars = axis.bar(positions, values, color=colors, width=0.72)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    axis.set_xticks(positions, labels, fontsize=12)
    axis.set_ylabel("Perte de comptes estimée (%)", fontsize=15)
    axis.set_title(
        "Perte de comptes estimée par acquisition",
        fontsize=22,
        weight="bold",
        pad=16,
    )
    axis.tick_params(axis="y", labelsize=13)
    axis.grid(axis="y", linestyle="--", alpha=0.28)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def build_methodology(
    *, reference_label: str, count_support: str
) -> str:
    support_label = str(slopes.COUNT_SUPPORTS[count_support]["label"])
    return f"""COMPARAISON DE L'INTEGRATION DU TEMPS MORT GLOBAL
====================================================

Reference d'activite : {reference_label}
Support planaire     : {support_label}
Fenetre              : photopeak brut
Combinaison          : moyenne geometrique globale sqrt(somme AP * somme PA)
Ajustement           : pente et intercept libres sur les trois premiers points

Sans DTCF : R = sqrt(C_AP*C_PA) / duree.
Avec DTCF: R_corr = R * DTCF.

Le DTCF est calcule une fois par acquisition a partir de la moyenne arithmetique
des taux bruts AP et PA dans les quatre fenetres. Il est applique comme un
facteur scalaire uniforme au taux primaire. Les donnees, le crop, la duree et
l'activite de reference sont identiques entre les deux scenarios.

Les erreurs sont descriptives: les memes trois points servent a ajuster et a
evaluer chaque droite. Cette section mesure donc l'effet du DTCF sur les pentes,
les sensibilites et les residus; elle ne constitue pas une validation externe.
"""


def run_dead_time_comparison(
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    reference_label: str,
    count_support: str,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, points = build_comparison_rows(rows, count_support=count_support)
    outputs = {
        "metrics_csv": _write_csv(output_dir / "metriques_sans_vs_avec_dtcf.csv", metrics),
        "points_csv": _write_csv(output_dir / "comparaison_par_point.csv", points),
        "relation": plot_activity_rate_relations(
            points,
            metrics,
            output_dir / "01_relation_activite_photopeak_sans_vs_avec_dtcf.png",
            reference_label=reference_label,
        ),
        "sensitivity": _plot_paired_metric(
            metrics,
            output_dir / "02_sensibilite_sans_vs_avec_dtcf.png",
            field="slope_cps_per_mbq",
            ylabel="Sensibilité ajustée (cps/MBq)",
            title="Sensibilité avec et sans correction du temps mort",
            digits=2,
        ),
        "mare": _plot_paired_metric(
            metrics,
            output_dir / "03_mare_sans_vs_avec_dtcf.png",
            field="mare_activity_percent",
            ylabel="MARE descriptive (%)",
            title="Erreur descriptive avec et sans correction du temps mort",
            digits=1,
        ),
        "count_loss": plot_count_loss(
            points, output_dir / "04_perte_comptes_par_acquisition.png"
        ),
    }
    methodology = output_dir / "methodologie.txt"
    methodology.write_text(
        build_methodology(
            reference_label=reference_label, count_support=count_support
        ),
        encoding="utf-8",
    )
    outputs["methodology"] = methodology
    return outputs
