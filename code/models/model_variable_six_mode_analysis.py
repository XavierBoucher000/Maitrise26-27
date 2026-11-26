"""Audit M-model spectral variables across six planar counting modes.

The analysis does not refit M0--M9.  It recomputes every spectral component
used by M1--M9 on the same factorial design used for the wide-spectrum audit:

* full image versus Q/SPECT-guided crop;
* AP+PA, pixelwise geometric mean, and global geometric mean.

Variables are formed from total counts after energy-window-width and duration
normalisation, exactly as in the v3 model engine.  Ratios are never calculated
pixel by pixel.  M0, M0b and J0 have no spectral predictor and are documented
but are therefore absent from the variable figures.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import figure_layout
from corrections.dead_time import explore_wide_spectrum_ratios as wide
from models import patient_sensitivity_generalized as generalized


OUTPUT_DIR = figure_layout.shared_dir(__file__)
MASTER_TABLE = (
    figure_layout.shared_dir(generalized.__file__) / "analysis_master_table.csv"
)

WINDOWS = (
    "lower_scatter",
    "photopeak",
    "upper_scatter",
    "low_energy_scatter",
)

VARIABLE_SPECS = (
    {
        "key": "M1",
        "component": "general/photopeak",
        "value_field": "m1_log_general_over_photopeak",
        "ratio_field": "m1_general_over_photopeak_ratio",
        "title": "M1 — log(général / photopeak)",
    },
    {
        "key": "M2-APPA",
        "component": "asymétrie AP/PA du photopeak",
        "value_field": "m2_photopeak_ap_pa_asymmetry",
        "ratio_field": None,
        "title": "M2 — asymétrie AP/PA du photopeak",
    },
    {
        "key": "M4",
        "component": "diffusé adjacent/photopeak",
        "value_field": "m4_log_adjacent_over_photopeak",
        "ratio_field": "m4_adjacent_over_photopeak_ratio",
        "title": "M4 — log(diffusé adjacent / photopeak)",
    },
    {
        "key": "M5",
        "component": "fraction conservée après TEW",
        "value_field": "m5_tew_retained_fraction",
        "ratio_field": "m5_tew_retained_fraction",
        "title": "M5 — fraction conservée après TEW",
    },
    {
        "key": "M6",
        "component": "fraction photopeak des quatre fenêtres",
        "value_field": "m6_photopeak_all_fraction",
        "ratio_field": "m6_photopeak_all_fraction",
        "title": "M6 — fraction photopeak / quatre fenêtres",
    },
    {
        "key": "M7",
        "component": "fenêtre inférieure/photopeak",
        "value_field": "m7_log_lower_over_photopeak",
        "ratio_field": "m7_lower_over_photopeak_ratio",
        "title": "M7 — log(fenêtre inférieure / photopeak)",
    },
    {
        "key": "M8",
        "component": "fenêtre supérieure/photopeak",
        "value_field": "m8_log_upper_over_photopeak",
        "ratio_field": "m8_upper_over_photopeak_ratio",
        "title": "M8 — log(fenêtre supérieure / photopeak)",
    },
    {
        "key": "M9-ratio",
        "component": "photopeak/général",
        "value_field": "m9_log_photopeak_over_general",
        "ratio_field": "m9_photopeak_over_general_ratio",
        "title": "M9 — log(photopeak / général)",
    },
    {
        "key": "M9-APPA",
        "component": "asymétrie AP/PA des quatre fenêtres",
        "value_field": "m9_all_window_ap_pa_asymmetry",
        "ratio_field": None,
        "title": "M9 — asymétrie AP/PA des quatre fenêtres",
    },
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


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


def _float(row: Mapping[str, Any], field: str) -> float:
    value = float(row[field])
    if not np.isfinite(value):
        raise ValueError(f"Non-finite value for {field}")
    return value


def _safe_log_ratio(numerator: float, denominator: float) -> float:
    if numerator <= 0.0 or denominator <= 0.0:
        raise ValueError("Spectral ratios require positive totals")
    return float(np.log(numerator / denominator))


def _cycle_sort(row: Mapping[str, Any]) -> tuple[int, str, str]:
    return figure_layout.patient_cycle_sort_key(
        str(row["patient_id"]), str(row["cycle_id"])
    )


def build_variable_rows(
    master_rows: Sequence[Mapping[str, Any]],
    body_by_dataset: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    """Recompute the M1--M9 components for every support/count mode."""
    output: list[dict[str, Any]] = []
    for source in master_rows:
        duration = _float(source, "actual_frame_duration_s")
        activity = _float(source, "qspect_activity_at_planar_time_mbq")
        dtcf = _float(source, "dead_time_dtcf")
        if min(duration, activity, dtcf) <= 0.0:
            raise ValueError("Duration, Q/SPECT activity and DTCF must be positive")
        widths = {
            window: _float(source, f"energy_width_{window}_kev")
            for window in WINDOWS
        }
        body = body_by_dataset.get(str(source["dataset_key"]), {})

        for support, support_label in wide.COUNT_SUPPORTS:
            photo_ap_density = _float(
                source, f"counts_{support}_photopeak_ap_counts"
            ) / (widths["photopeak"] * duration)
            photo_pa_density = _float(
                source, f"counts_{support}_photopeak_pa_counts"
            ) / (widths["photopeak"] * duration)
            all_ap_density = sum(
                _float(source, f"counts_{support}_{window}_ap_counts")
                / (widths[window] * duration)
                for window in WINDOWS
            )
            all_pa_density = sum(
                _float(source, f"counts_{support}_{window}_pa_counts")
                / (widths[window] * duration)
                for window in WINDOWS
            )
            photo_asymmetry = abs(
                0.5 * _safe_log_ratio(photo_ap_density, photo_pa_density)
            )
            all_asymmetry = abs(
                0.5 * _safe_log_ratio(all_ap_density, all_pa_density)
            )

            for combination, count_suffix, combination_label in wide.COUNT_COMBINATIONS:
                density = {
                    window: _float(
                        source, f"counts_{support}_{window}_{count_suffix}"
                    )
                    / (widths[window] * duration)
                    for window in WINDOWS
                }
                lower = density["lower_scatter"]
                photopeak = density["photopeak"]
                upper = density["upper_scatter"]
                general = density["low_energy_scatter"]
                adjacent = lower + upper
                all_density = sum(density.values())
                primary_counts = _float(
                    source, f"counts_{support}_primary_tew_{count_suffix}"
                )
                photopeak_counts = _float(
                    source, f"counts_{support}_photopeak_{count_suffix}"
                )
                if min(
                    lower,
                    photopeak,
                    upper,
                    general,
                    all_density,
                    primary_counts,
                    photopeak_counts,
                ) <= 0.0:
                    raise ValueError(
                        f"Non-positive model input for {source.get('dataset_key')} "
                        f"{source.get('timepoint')} ({support}, {combination})"
                    )

                m1_ratio = general / photopeak
                m4_ratio = adjacent / photopeak
                m5_fraction = primary_counts / photopeak_counts
                m6_fraction = photopeak / all_density
                m7_ratio = lower / photopeak
                m8_ratio = upper / photopeak
                m9_ratio = photopeak / general
                raw_rate = photopeak_counts / duration * dtcf
                primary_rate = primary_counts / duration * dtcf

                output.append(
                    {
                        "dataset_key": source["dataset_key"],
                        "patient_id": source["patient_id"],
                        "cycle_id": source["cycle_id"],
                        "timepoint": source["timepoint"],
                        "planar_day": _float(source, "planar_day"),
                        "count_support": support,
                        "count_support_label": support_label,
                        "count_combination": combination,
                        "count_combination_label": combination_label,
                        "m1_general_over_photopeak_ratio": m1_ratio,
                        "m1_log_general_over_photopeak": float(np.log(m1_ratio)),
                        "m2_photopeak_ap_pa_asymmetry": photo_asymmetry,
                        "m4_adjacent_over_photopeak_ratio": m4_ratio,
                        "m4_log_adjacent_over_photopeak": float(np.log(m4_ratio)),
                        "m5_tew_retained_fraction": m5_fraction,
                        "m6_photopeak_all_fraction": m6_fraction,
                        "m7_lower_over_photopeak_ratio": m7_ratio,
                        "m7_log_lower_over_photopeak": float(np.log(m7_ratio)),
                        "m8_upper_over_photopeak_ratio": m8_ratio,
                        "m8_log_upper_over_photopeak": float(np.log(m8_ratio)),
                        "m9_photopeak_over_general_ratio": m9_ratio,
                        "m9_log_photopeak_over_general": float(np.log(m9_ratio)),
                        "m9_all_window_ap_pa_asymmetry": all_asymmetry,
                        "raw_effective_sensitivity_cps_per_mbq": raw_rate / activity,
                        "tew_effective_sensitivity_cps_per_mbq": primary_rate / activity,
                        **body,
                    }
                )

    support_order = {
        name: index for index, (name, _label) in enumerate(wide.COUNT_SUPPORTS)
    }
    combination_order = {
        name: index
        for index, (name, _suffix, _label) in enumerate(wide.COUNT_COMBINATIONS)
    }
    return sorted(
        output,
        key=lambda row: (
            *_cycle_sort(row),
            float(row["planar_day"]),
            support_order[str(row["count_support"])],
            combination_order[str(row["count_combination"])],
        ),
    )


def _sample_sd(values: Sequence[float]) -> float:
    return float(np.std(np.asarray(values, dtype=float), ddof=1)) if len(values) > 1 else math.nan


def _sample_cv(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    if array.size < 2 or float(np.mean(array)) == 0.0:
        return math.nan
    return 100.0 * float(np.std(array, ddof=1) / np.mean(array))


def summarize_variables(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["dataset_key"]),
            str(row["count_support"]),
            str(row["count_combination"]),
        )
        grouped.setdefault(key, []).append(row)
    output: list[dict[str, Any]] = []
    for group in grouped.values():
        first = group[0]
        for spec in VARIABLE_SPECS:
            values = [float(row[str(spec["value_field"])]) for row in group]
            ratio_field = spec["ratio_field"]
            ratios = (
                [float(row[str(ratio_field)]) for row in group]
                if ratio_field is not None
                else []
            )
            output.append(
                {
                    "dataset_key": first["dataset_key"],
                    "patient_id": first["patient_id"],
                    "cycle_id": first["cycle_id"],
                    "count_support": first["count_support"],
                    "count_support_label": first["count_support_label"],
                    "count_combination": first["count_combination"],
                    "count_combination_label": first["count_combination_label"],
                    "variable_key": spec["key"],
                    "variable_component": spec["component"],
                    "number_of_timepoints": len(group),
                    "mean_model_value": float(np.mean(values)),
                    "sd_model_value": _sample_sd(values),
                    "mean_underlying_ratio": (
                        float(np.mean(ratios)) if ratios else math.nan
                    ),
                    "cv_underlying_ratio_percent": (
                        _sample_cv(ratios) if ratios else math.nan
                    ),
                    "weight_over_height_kg_per_m": first.get(
                        "weight_over_height_kg_per_m"
                    ),
                }
            )
    return sorted(
        output,
        key=lambda row: (
            *_cycle_sort(row),
            str(row["variable_key"]),
            str(row["count_support"]),
            str(row["count_combination"]),
        ),
    )


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def _mode_rows(
    rows: Sequence[Mapping[str, Any]], support: str, combination: str
) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if str(row["count_support"]) == support
        and str(row["count_combination"]) == combination
    ]


def plot_variable_vs_time(
    rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any], path: Path
) -> Path:
    figure, axes = plt.subplots(
        2, 3, figsize=(17.5, 10.2), facecolor="white", layout="constrained"
    )
    datasets = list(dict.fromkeys(str(row["dataset_key"]) for row in rows))
    for support_index, (support, support_label) in enumerate(wide.COUNT_SUPPORTS):
        for combination_index, (combination, _suffix, combination_label) in enumerate(
            wide.COUNT_COMBINATIONS
        ):
            axis = axes[support_index, combination_index]
            panel_rows = _mode_rows(rows, support, combination)
            for dataset in datasets:
                selected = [
                    row
                    for row in panel_rows
                    if str(row["dataset_key"]) == dataset
                ]
                if not selected:
                    continue
                selected.sort(key=lambda row: float(row["planar_day"]))
                patient = str(selected[0]["patient_id"])
                cycle = str(selected[0]["cycle_id"])
                axis.plot(
                    [float(row["planar_day"]) for row in selected],
                    [float(row[str(spec["value_field"])]) for row in selected],
                    marker="o",
                    markersize=6,
                    linewidth=2.0,
                    color=wide.CYCLE_COLORS.get((patient, cycle), "#777777"),
                    label=wide._cycle_label(patient, cycle),
                )
            axis.set_title(combination_label, fontsize=17, fontweight="bold")
            axis.set_xlabel("Temps (jours)", fontsize=14)
            if combination_index == 0:
                axis.set_ylabel(f"{support_label}\nValeur de la variable", fontsize=14)
            axis.tick_params(labelsize=12)
            axis.grid(alpha=0.25, linestyle="--")
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=5,
        frameon=False,
        fontsize=12,
    )
    figure.suptitle(str(spec["title"]), fontsize=22, fontweight="bold")
    return _save(figure, path)


def _mode_labels() -> list[str]:
    return [
        f"{support_label}\n{combination_label}"
        for _support, support_label in wide.COUNT_SUPPORTS
        for _combination, _suffix, combination_label in wide.COUNT_COMBINATIONS
    ]


def _mode_keys() -> list[tuple[str, str]]:
    return [
        (support, combination)
        for support, _label in wide.COUNT_SUPPORTS
        for combination, _suffix, _label2 in wide.COUNT_COMBINATIONS
    ]


def plot_ratio_stability_summary(
    summaries: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    ratio_specs = [spec for spec in VARIABLE_SPECS if spec["ratio_field"] is not None]
    modes = _mode_keys()
    matrix = np.full((len(ratio_specs), len(modes)), np.nan)
    for row_index, spec in enumerate(ratio_specs):
        for column_index, (support, combination) in enumerate(modes):
            values = [
                float(row["cv_underlying_ratio_percent"])
                for row in summaries
                if row["variable_key"] == spec["key"]
                and row["count_support"] == support
                and row["count_combination"] == combination
            ]
            matrix[row_index, column_index] = float(np.median(values))
    figure, axis = plt.subplots(
        figsize=(14.5, 8.0), facecolor="white", layout="constrained"
    )
    vmax = max(10.0, float(np.nanmax(matrix)))
    image = axis.imshow(matrix, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if value > 0.58 * vmax else "black",
            )
    axis.set_xticks(np.arange(len(modes)), _mode_labels(), rotation=30, ha="right")
    axis.set_yticks(
        np.arange(len(ratio_specs)),
        [f"{spec['key']} — {spec['component']}" for spec in ratio_specs],
    )
    axis.tick_params(labelsize=12)
    axis.set_title(
        "Variabilité intra-cycle médiane des ratios utilisés par les modèles",
        fontsize=20,
        fontweight="bold",
        pad=14,
    )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.88)
    colorbar.set_label("CV médian des cinq cycles (%)", fontsize=13)
    colorbar.ax.tick_params(labelsize=11)
    return _save(figure, path)


def _pearson(x_values: Sequence[float], y_values: Sequence[float]) -> float:
    if len(x_values) < 3:
        return math.nan
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def plot_feature_sensitivity_correlations(
    rows: Sequence[Mapping[str, Any]],
    sensitivity_field: str,
    sensitivity_label: str,
    path: Path,
) -> Path:
    modes = _mode_keys()
    matrix = np.full((len(VARIABLE_SPECS), len(modes)), np.nan)
    for row_index, spec in enumerate(VARIABLE_SPECS):
        for column_index, (support, combination) in enumerate(modes):
            selected = _mode_rows(rows, support, combination)
            matrix[row_index, column_index] = _pearson(
                [float(row[str(spec["value_field"])]) for row in selected],
                [float(np.log(float(row[sensitivity_field]))) for row in selected],
            )
    figure, axis = plt.subplots(
        figsize=(14.5, 9.0), facecolor="white", layout="constrained"
    )
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if abs(value) > 0.58 else "black",
            )
    axis.set_xticks(np.arange(len(modes)), _mode_labels(), rotation=30, ha="right")
    axis.set_yticks(
        np.arange(len(VARIABLE_SPECS)),
        [f"{spec['key']} — {spec['component']}" for spec in VARIABLE_SPECS],
    )
    axis.tick_params(labelsize=11)
    axis.set_title(
        f"Association descriptive avec la sensibilité effective — {sensitivity_label}",
        fontsize=20,
        fontweight="bold",
        pad=14,
    )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.88)
    colorbar.set_label("Corrélation de Pearson r", fontsize=13)
    colorbar.ax.tick_params(labelsize=11)
    return _save(figure, path)


def plot_body_correlations(
    summaries: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    modes = _mode_keys()
    matrix = np.full((len(VARIABLE_SPECS), len(modes)), np.nan)
    for row_index, spec in enumerate(VARIABLE_SPECS):
        for column_index, (support, combination) in enumerate(modes):
            selected = [
                row
                for row in summaries
                if row["variable_key"] == spec["key"]
                and row["count_support"] == support
                and row["count_combination"] == combination
                and row.get("weight_over_height_kg_per_m") not in (None, "")
            ]
            # A patient with multiple cycles must not receive extra statistical
            # weight in this body-size audit.  Collapse all available cycles to
            # one mean feature value per patient before calculating Pearson r.
            by_patient: dict[str, list[Mapping[str, Any]]] = {}
            for row in selected:
                by_patient.setdefault(str(row["patient_id"]), []).append(row)
            patient_values = [
                (
                    float(np.mean([float(row["mean_model_value"]) for row in group])),
                    float(group[0]["weight_over_height_kg_per_m"]),
                )
                for group in by_patient.values()
            ]
            matrix[row_index, column_index] = _pearson(
                [feature for feature, _body_size in patient_values],
                [body_size for _feature, body_size in patient_values],
            )
    figure, axis = plt.subplots(
        figsize=(14.5, 9.0), facecolor="white", layout="constrained"
    )
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if abs(value) > 0.58 else "black",
            )
    axis.set_xticks(np.arange(len(modes)), _mode_labels(), rotation=30, ha="right")
    axis.set_yticks(
        np.arange(len(VARIABLE_SPECS)),
        [f"{spec['key']} — {spec['component']}" for spec in VARIABLE_SPECS],
    )
    axis.tick_params(labelsize=11)
    axis.set_title(
        "Association descriptive avec le poids / taille — moyenne par patient",
        fontsize=20,
        fontweight="bold",
        pad=14,
    )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.88)
    colorbar.set_label("Corrélation de Pearson r", fontsize=13)
    colorbar.ax.tick_params(labelsize=11)
    return _save(figure, path)


def build_report(
    rows: Sequence[Mapping[str, Any]], summaries: Sequence[Mapping[str, Any]]
) -> str:
    modes = _mode_keys()
    lines = [
        "AUDIT DES VARIABLES SPECTRALES M1-M9 DANS SIX MODES",
        "====================================================",
        "",
        "Portee",
        "------",
        f"- {len({(row['dataset_key'], row['timepoint']) for row in rows})} acquisitions, "
        f"{len({row['dataset_key'] for row in rows})} cycles et "
        f"{len({row['patient_id'] for row in rows})} patients.",
        "- Les six modes combinent image complete/crop Q/SPECT et AP+PA/GM pixel/GM globale.",
        "- Les totaux de chaque fenetre sont normalises par la largeur energetique et la duree.",
        "- Les ratios sont formes apres sommation spatiale; ils ne sont pas pixel par pixel.",
        "- M0, M0b et J0 n'ont aucune variable spectrale et ne sont pas testes ici.",
        "- M2 ajoute l'asymetrie AP/PA du photopeak a M1.",
        "- M9 combine l'inverse spectral de M1 avec l'asymetrie AP/PA des quatre fenetres.",
        "",
        "Variabilite temporelle mediane des ratios sous-jacents",
        "-----------------------------------------------------",
    ]
    for spec in VARIABLE_SPECS:
        if spec["ratio_field"] is None:
            continue
        values = [
            float(row["cv_underlying_ratio_percent"])
            for row in summaries
            if row["variable_key"] == spec["key"]
        ]
        lines.append(
            f"- {spec['key']} ({spec['component']}): mediane {np.median(values):.1f}% "
            f"sur les {len(modes)} modes et cinq cycles."
        )
    lines.extend(
        [
            "",
            "Interpretation prudente",
            "-----------------------",
            "- Une faible variabilite temporelle ne prouve pas qu'une variable predit bien",
            "  la sensibilite; elle indique seulement qu'elle est reproductible dans un cycle.",
        "- Les correlations avec la sensibilite ne sont pas independantes au sens strict:",
        "  plusieurs ratios et la sensibilite partagent les memes comptes du photopeak.",
        "  Elles servent a explorer les variables, pas a demontrer leur pouvoir predictif.",
            "- Les correlations avec la sensibilite et le gabarit sont descriptives et non",
            "  validees: cinq cycles proviennent de seulement trois patients.",
        "- Pour le gabarit, les cycles sont d'abord moyennes par patient afin qu'un",
        "  patient avec deux cycles ne recoive pas un poids statistique double.",
            "- Le crop est guide par le Q/SPECT et demeure une branche de developpement.",
            "- Les modes image complete sont les branches compatibles avec un futur usage",
            "  planaire sans CT ni Q/SPECT pour definir le support.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_analysis(
    output_dir: Path = OUTPUT_DIR, master_table: Path = MASTER_TABLE
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    datasets, _inventory = generalized.discover_dataset_specs(minimum_pairs=2)
    _header_rows, body = wide.qspect_header_inventory(datasets)
    rows = build_variable_rows(_read_csv(master_table), body)
    summaries = summarize_variables(rows)
    outputs: dict[str, Path] = {
        "values": _write_csv(
            output_dir / "model_variables_six_modes_values.csv", rows
        ),
        "summary": _write_csv(
            output_dir / "model_variables_six_modes_cycle_summary.csv", summaries
        ),
    }
    for index, spec in enumerate(VARIABLE_SPECS, start=1):
        slug = str(spec["key"]).lower().replace("-", "_")
        outputs[f"time_{spec['key']}"] = plot_variable_vs_time(
            rows,
            spec,
            output_dir / f"{index:02d}_{slug}_six_modes_vs_time.png",
        )
    outputs["ratio_stability"] = plot_ratio_stability_summary(
        summaries, output_dir / "10_ratio_stability_summary.png"
    )
    outputs["raw_sensitivity_correlations"] = plot_feature_sensitivity_correlations(
        rows,
        "raw_effective_sensitivity_cps_per_mbq",
        "photopeak brut",
        output_dir / "11_variables_vs_raw_sensitivity.png",
    )
    outputs["tew_sensitivity_correlations"] = plot_feature_sensitivity_correlations(
        rows,
        "tew_effective_sensitivity_cps_per_mbq",
        "comptes primaires après TEW",
        output_dir / "12_variables_vs_tew_sensitivity.png",
    )
    outputs["body_correlations"] = plot_body_correlations(
        summaries, output_dir / "13_variables_vs_weight_height.png"
    )
    report_path = output_dir / "methodologie_et_interpretation.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_report(rows, summaries), encoding="utf-8")
    outputs["report"] = report_path
    return outputs


def main() -> None:
    for label, path in run_analysis().items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
