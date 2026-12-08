"""Audit M-model spectral variables across six planar counting modes.

The descriptive analysis recomputes the spectral components
used by M1--M9 on the same factorial design used for the wide-spectrum audit:

* full image versus Q/SPECT-guided crop;
* AP+PA, pixelwise geometric mean, and global geometric mean.

Variables are formed from total counts after energy-window-width and duration
normalisation, exactly as in the v3 model engine.  Ratios are never calculated
pixel by pixel.  M0, M0b and J0 have no spectral predictor and are documented
but are therefore absent from the descriptive variable figures. A separate
crop-only section compares spectral candidates and counting modes on held-out
patients, without modifying the v3 model or its outputs.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullFormatter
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

CROP_COMBINATIONS = (("gm_pixel", "GM pixel"), ("gm_global", "GM globale"), ("ap_pa", "AP+PA"))
CROP_RATES = (("raw", "Photopeak brut"), ("tew", "Photopeak après TEW"))
WIDE_PRIMARY_LABEL = "Large spectre / photopeak après TEW"
SPECTRAL_SUMMARY_MODELS = (
    "M0", "photopeak_only", "lower_general", "M7", "M6", "M1", "wide_photopeak", "wide_primary",
)
SPECTRAL_SUMMARY_FILENAME = "10_variables_spectrales_six_modes.png"
# Log-ratios match v3 except M6, which is used untransformed in v3.
CROP_MODELS = {
    "M0": ("Sensibilité constante", ()),
    "M0b": ("Pente à l’origine", ()),
    "M1": ("General / Photopeak (M1)", ("m1_log_general_over_photopeak",)),
    "M4": ("(Lower + Upper) / Photopeak (M4)", ("m4_log_adjacent_over_photopeak",)),
    "M6": ("Fraction du photopeak (M6)", ("m6_photopeak_all_fraction",)),
    "M7": ("Lower / Photopeak (M7)", ("m7_log_lower_over_photopeak",)),
    "M8": ("Upper / Photopeak (M8)", ("m8_log_upper_over_photopeak",)),
    "photopeak_only": ("Photopeak seul", ("log_density_photopeak",)),
    "lower_only": ("Lower scatter seul", ("log_density_lower_scatter",)),
    "upper_only": ("Upper scatter seul", ("log_density_upper_scatter",)),
    "general_only": ("General scatter seul", ("log_density_low_energy_scatter",)),
    "lower_general": ("Lower / General", ("log_lower_over_general",)),
    "lower_upper": ("Lower / Upper", ("log_lower_over_upper",)),
    "wide_photopeak": ("Large spectre / photopeak brut", ("log_wide_over_photopeak",)),
    "wide_primary": (WIDE_PRIMARY_LABEL, ("log_wide_over_primary",)),
    "M1+M7": ("M1 + Lower / Photopeak", ("m1_log_general_over_photopeak", "m7_log_lower_over_photopeak")),
    "M1+lower_upper": ("M1 + Lower / Upper", ("m1_log_general_over_photopeak", "log_lower_over_upper")),
    "gm_overlap": ("GM pixel / GM globale (Photopeak)", ("log_photopeak_gm_overlap",)),
    "lower_general_view_asymmetry": ("Asymétrie AP/PA de Lower / General", ("lower_general_view_asymmetry",)),
    "M1+gm_overlap": ("M1 + GM pixel / GM globale", ("m1_log_general_over_photopeak", "log_photopeak_gm_overlap")),
    "M1+lower_general_view_asymmetry": (
        "M1 + asymétrie AP/PA de Lower / General",
        ("m1_log_general_over_photopeak", "lower_general_view_asymmetry"),
    ),
}

# Keep the rows in the same order for both counting rates so that a change
# in performance is directly comparable. The partitions are visual only.
CROP_MODEL_FAMILIES = (
    ("M0", "M0b"),
    ("photopeak_only", "lower_only", "upper_only", "general_only"),
    ("M1", "M4", "M6", "M7", "M8", "lower_general", "lower_upper",
     "wide_photopeak", "wide_primary"),
    ("gm_overlap", "lower_general_view_asymmetry", "M1+M7", "M1+lower_upper",
     "M1+gm_overlap", "M1+lower_general_view_asymmetry"),
)

# Every predictor not already shown in VARIABLE_SPECS gets its own time series.
# Show positive quantities before their log transform for physical readability.
COMPLEMENTARY_TIME_SPECS = tuple(
    {
        "key": key,
        "value_field": CROP_MODELS[key][1][0],
        "title": (
            f"{WIDE_PRIMARY_LABEL} au fil des acquisitions"
            if key == "wide_primary" else f"{CROP_MODELS[key][0]} au fil des acquisitions"
        ),
        "filename": filename,
        "axis_label": axis_label,
        "display_unlogged": display_unlogged,
        "same_across_combinations": same_across_combinations,
        "share_y": True,
    }
    for key, filename, axis_label, display_unlogged, same_across_combinations in (
        ("wide_photopeak", "01_wide_spectrum_photopeak", "Ratio de comptes (sans unité)", True, False),
        ("wide_primary", "02_wide_spectrum_primary", "Ratio de comptes (sans unité)", True, False),
        ("lower_general", "03_lower_general", "Ratio de densités (sans unité)", True, False),
        ("lower_upper", "04_lower_upper", "Ratio de densités (sans unité)", True, False),
        ("photopeak_only", "05_photopeak", "Densité (cps/keV)", True, False),
        ("lower_only", "06_lower_scatter", "Densité (cps/keV)", True, False),
        ("upper_only", "07_upper_scatter", "Densité (cps/keV)", True, False),
        ("general_only", "08_general_scatter", "Densité (cps/keV)", True, False),
        ("gm_overlap", "09_gm_pixel_sur_gm_globale", "Ratio de comptes (sans unité)", True, True),
        ("lower_general_view_asymmetry", "10_asymetrie_ap_pa_lower_general",
         "Asymétrie (sans unité)", False, True),
    )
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
            def lower_general_view(view: str) -> float:
                return _safe_log_ratio(
                    _float(source, f"counts_{support}_lower_scatter_{view}_counts"),
                    _float(source, f"counts_{support}_low_energy_scatter_{view}_counts"),
                )

            lower_general_view_asymmetry = abs(
                lower_general_view("ap") - lower_general_view("pa")
            )
            photopeak_gm_overlap = _safe_log_ratio(
                _float(source, f"counts_{support}_photopeak_gm_counts"),
                _float(source, f"counts_{support}_photopeak_gm_global_counts"),
            )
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
                counts = {
                    window: _float(source, f"counts_{support}_{window}_{count_suffix}")
                    for window in WINDOWS
                }
                density = {
                    window: counts[window] / (widths[window] * duration)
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
                        **{f"log_density_{key}": float(np.log(value)) for key, value in density.items()},
                        "log_lower_over_general": _safe_log_ratio(lower, general),
                        "log_lower_over_upper": _safe_log_ratio(lower, upper),
                        "log_wide_over_photopeak": _safe_log_ratio(sum(counts.values()), photopeak_counts),
                        "log_wide_over_primary": _safe_log_ratio(sum(counts.values()), primary_counts),
                        "log_photopeak_gm_overlap": photopeak_gm_overlap,
                        "lower_general_view_asymmetry": lower_general_view_asymmetry,
                        "photopeak_counts": photopeak_counts,
                        "primary_counts": primary_counts,
                        "local_dwell_time_s": source.get("local_dwell_time_s"),
                        "dead_time_dtcf": dtcf,
                        "reference_activity_mbq": activity,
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
    invariant = spec.get("same_across_combinations", False)
    combinations = (("gm_pixel", "", ""),) if invariant else wide.COUNT_COMBINATIONS
    figure, axes = plt.subplots(
        2, len(combinations), figsize=(9.8, 8.2) if invariant else (17.5, 10.2),
        facecolor="white", layout="constrained", squeeze=False, sharey=spec.get("share_y", False),
    )
    display = np.exp if spec.get("display_unlogged", False) else float
    axis_label = str(spec.get("axis_label", "Valeur de la variable"))
    datasets = list(dict.fromkeys(str(row["dataset_key"]) for row in rows))
    for support_index, (support, support_label) in enumerate(wide.COUNT_SUPPORTS):
        for combination_index, (combination, _suffix, combination_label) in enumerate(combinations):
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
                    [display(float(row[str(spec["value_field"])])) for row in selected],
                    marker="o",
                    markersize=6,
                    linewidth=2.0,
                    color=wide.CYCLE_COLORS.get((patient, cycle), "#777777"),
                    label=wide._cycle_label(patient, cycle),
                )
            axis.set_title(support_label if invariant else combination_label,
                           fontsize=17, fontweight="bold")
            axis.set_xlabel("Temps (jours)", fontsize=14)
            if combination_index == 0:
                axis.set_ylabel(axis_label if invariant else f"{support_label}\n{axis_label}", fontsize=14)
            axis.tick_params(labelsize=12)
            axis.grid(alpha=0.25, linestyle="--")
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=3 if invariant else 5,
        frameon=False,
        fontsize=12,
    )
    figure.suptitle(str(spec["title"]), fontsize=22, fontweight="bold")
    return _save(figure, path)


def write_complementary_time_plots(
    rows: Sequence[Mapping[str, Any]], output_dir: Path,
) -> dict[str, Path]:
    """Show the added crop-validation predictors without refitting the models."""
    output_dir = output_dir / "variables_complementaires_vs_temps"
    outputs = {
        f"time_{spec['key']}": plot_variable_vs_time(rows, spec, output_dir / f"{spec['filename']}.png")
        for spec in COMPLEMENTARY_TIME_SPECS
    }
    note = output_dir / "methodologie.txt"
    note.write_text(
        "Variables complémentaires de la validation interpatient\n"
        "======================================================\n\n"
        "Même table maître que la validation par patient. Le temps 0 est la première acquisition\n"
        "planaire disponible de chaque cycle, pas forcément J0. Même échelle verticale entre\n"
        "les panneaux d’une figure.\n\n"
        "Wide spectrum = somme des comptes des quatre fenêtres brutes du mode choisi, sans\n"
        "normalisation par leur largeur. Photopeak = comptes bruts du photopeak. Primary counts\n"
        "= comptes du photopeak après TEW (correction par vue avant combinaison AP/PA).\n"
        "Les deux ratios Wide spectrum sont affichés avant leur transformation logarithmique.\n\n"
        "Lower / General et Lower / Upper divisent les densités spectrales en cps/keV. Les\n"
        "fenêtres seules sont affichées en cps/keV (comptes / largeur de fenêtre / durée de trame),\n"
        "avant le log. Ces densités ne sont pas les taux du modèle normalisés au dwell local.\n\n"
        "GM pixel / GM globale est un rapport entre deux combinaisons du photopeak.\n"
        "L’asymétrie compare les log-ratios Lower / General des vues AP et PA et prend leur\n"
        "écart absolu. Ces deux variables ont une seule valeur par support : inutile de répéter\n"
        "le même tracé dans les trois colonnes de combinaison AP/PA.\n\n"
        "M0 et M0b n’utilisent aucune variable spectrale. Les modèles à deux prédicteurs\n"
        "(M1 + une autre variable) reprennent les deux courbes de leurs composantes; il n’existe\n"
        "pas de ratio unique M1+X. Pour évaluer la prédiction, voir validation_interpatient_crop.\n",
        encoding="utf-8",
    )
    outputs["complementary_time_methodology"] = note
    return outputs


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


def evaluate_crop_holdout(
    rows: Sequence[Mapping[str, Any]],
    models: Mapping[str, tuple[str, tuple[str, ...]]] = CROP_MODELS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Refit v3-style log-sensitivity models, holding out all cycles of one patient."""
    combination_rows = {
        combination: _mode_rows(rows, "crop", combination)
        for combination, _ in CROP_COMBINATIONS
    }
    cohorts = [
        {(row["dataset_key"], row["timepoint"]) for row in selected}
        for selected in combination_rows.values()
    ]
    if not cohorts[0] or any(
        keys != cohorts[0] or len(keys) != len(selected)
        for keys, selected in zip(cohorts, combination_rows.values())
    ):
        raise ValueError("All crop modes must contain the same unique acquisitions")

    metrics: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for combination, selected in combination_rows.items():
        patients = np.array([str(row["patient_id"]) for row in selected])
        patient_cycles = {
            patient: min(str(row["cycle_id"]) for row in selected if row["patient_id"] == patient)
            for patient in set(patients)
        }
        if len(patient_cycles) < 2:
            raise ValueError("Holdout validation requires at least two patients")
        patient_order = sorted(
            patient_cycles,
            key=lambda patient: figure_layout.patient_cycle_sort_key(patient, patient_cycles[patient]),
        )
        if any(row["local_dwell_time_s"] in (None, "") for row in selected):
            raise ValueError("Missing local dwell time; regenerate the generalized master table")
        dwell = np.array([_float(row, "local_dwell_time_s") for row in selected])
        dtcf = np.array([_float(row, "dead_time_dtcf") for row in selected])
        ref = np.array([_float(row, "reference_activity_mbq") for row in selected])
        if np.any(dwell <= 0.0) or np.any(ref <= 0.0) or np.any(dtcf <= 0.0):
            raise ValueError("Local dwell time, Q/SPECT activity and DTCF must be positive")
        for rate_mode, _ in CROP_RATES:
            field = "photopeak_counts" if rate_mode == "raw" else "primary_counts"
            rate = np.array([_float(row, field) for row in selected]) * dtcf / dwell
            if np.any(rate <= 0.0):
                raise ValueError(f"Non-positive crop rate for {combination}/{rate_mode}")
            sensitivity = rate / ref
            for key, (label, fields) in models.items():
                x = np.column_stack(
                    [np.ones(len(selected)), *([_float(row, field) for row in selected] for field in fields)]
                )
                for patient in patient_order:
                    test = patients == patient
                    train = ~test
                    fold = {
                        "combination": combination, "rate_mode": rate_mode, "model": key, "label": label,
                        "patient_id": patient, "first_cycle": patient_cycles[patient],
                        "n_train": int(train.sum()), "n_test": int(test.sum()),
                    }
                    if key == "M0":
                        beta = np.array([np.log(np.mean(sensitivity[train]))])
                    elif key == "M0b":
                        slope = np.dot(ref[train], rate[train]) / np.dot(ref[train], ref[train])
                        beta = np.array([np.log(slope)])
                    else:
                        beta, _, rank, _ = np.linalg.lstsq(x[train], np.log(sensitivity[train]), rcond=None)
                        if rank != x.shape[1]:
                            metrics.append({**fold, "status": "rank_deficient"})
                            continue
                    estimated_sensitivity = np.exp(x[test] @ beta)
                    predicted = rate[test] / estimated_sensitivity
                    err = 100 * (predicted / ref[test] - 1.0)
                    if not np.all(np.isfinite(err)):
                        metrics.append({**fold, "status": "non_finite_prediction"})
                        continue
                    in_range = np.all(
                        (x[test] >= x[train].min(axis=0)) & (x[test] <= x[train].max(axis=0)), axis=1
                    )
                    metrics.append({
                        **fold, "status": "ok", "mare_percent": float(np.mean(np.abs(err))),
                        "bias_percent": float(np.mean(err)), "max_abs_error_percent": float(np.max(np.abs(err))),
                        "n_extrapolated": int(np.sum(~in_range)), "log_intercept": float(beta[0]),
                        "coefficients": ";".join(map(str, beta[1:])),
                    })
                    for index, estimate, pred, error, inside in zip(
                        np.flatnonzero(test), estimated_sensitivity, predicted, err, in_range
                    ):
                        predictions.append({
                            **fold, "cycle_id": selected[index]["cycle_id"],
                            "timepoint": selected[index]["timepoint"], "reference_activity_mbq": ref[index],
                            "planar_rate_cps": rate[index], "predicted_sensitivity_cps_per_mbq": estimate,
                            "predicted_activity_mbq": pred, "relative_error_percent": error,
                            "extrapolated": not bool(inside),
                        })
    return metrics, predictions


def _macro_mare(
    metrics: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str, str], float]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in metrics:
        groups[(row["model"], row["combination"], row["rate_mode"])].append(row)
    return {
        key: float(np.mean([row["mare_percent"] for row in folds]))
        for key, folds in groups.items()
        if all(row["status"] == "ok" for row in folds)
    }


def _style_validation_axis(axis: plt.Axes, grid_axis: str) -> None:
    axis.set_axisbelow(True)
    axis.grid(axis=grid_axis, alpha=0.22, linestyle="--")
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=13)


def _percent_label(value: float) -> str:
    return f"{value:.1f}".replace(".", ",") + " %"


def plot_crop_variable_validation(
    macro: Mapping[tuple[str, str, str], float], path: Path
) -> Path:
    keys = ("M0", "photopeak_only", "lower_general", "M7", "M6", "M1", "wide_primary")
    values = [macro.get((key, "gm_pixel", "raw"), np.nan) for key in keys]
    figure, axis = plt.subplots(figsize=(11, 6.5), layout="constrained")
    axis.barh(
        range(len(keys)), values, height=0.63,
        color=["#606060" if key == "M0" else "#177B91" if key == "wide_primary" else "#37649C" for key in keys],
    )
    axis.set_yticks(range(len(keys)), [CROP_MODELS[key][0] for key in keys])
    axis.invert_yaxis()
    max_value = max((value for value in values if np.isfinite(value)), default=0.0)
    axis.set_xlim(0, max(max_value * 1.19, 1.0))
    for index, value in enumerate(values):
        label = _percent_label(value) if np.isfinite(value) else "Non estimable"
        axis.annotate(label, (value if np.isfinite(value) else 0.0, index),
                      xytext=(7, 0), textcoords="offset points", va="center", fontsize=13)
    axis.set_xlabel("MARE moyen par patient (%)", fontsize=16)
    _style_validation_axis(axis, "x")
    axis.set_title("Crop • Photopeak brut • GM pixel", fontsize=16, pad=10)
    figure.suptitle("Erreur de prédiction selon la variable spectrale", fontsize=22, fontweight="bold")
    return _save(figure, path)


def plot_crop_count_mode_validation(
    macro: Mapping[tuple[str, str, str], float], path: Path
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, layout="constrained")
    x = np.arange(len(CROP_COMBINATIONS))
    displayed = []
    models = (("M1", "General / Photopeak"), ("wide_primary", WIDE_PRIMARY_LABEL))
    for axis, (model, title) in zip(axes, models):
        for index, (rate, label) in enumerate(CROP_RATES):
            values = [macro.get((model, combination, rate), np.nan) for combination, _ in CROP_COMBINATIONS]
            displayed.extend(value for value in values if np.isfinite(value))
            containers = axis.bar(
                x + (index - 0.5) * 0.34, values, width=0.34,
                facecolor="#37649C" if index == 0 else "white", edgecolor="#24476D",
                hatch=None if index == 0 else "//", label=label,
            )
            axis.bar_label(containers, [_percent_label(value) if np.isfinite(value) else ""
                                       for value in values], padding=4, fontsize=12)
        axis.set_title(title, fontsize=16, fontweight="bold")
        axis.set_xticks(x, [label for _, label in CROP_COMBINATIONS])
        _style_validation_axis(axis, "y")
    axes[0].set_ylim(0, max(max(displayed, default=0.0) * 1.2, 1.0))
    axes[0].set_ylabel("MARE moyen par patient (%)", fontsize=16)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=12)
    figure.suptitle("Effet du traitement planaire sur le même crop", fontsize=22, fontweight="bold")
    return _save(figure, path)


def plot_crop_spectral_summary(
    macro: Mapping[tuple[str, str, str], float], path: Path,
) -> Path:
    """Compare matched crop modes, with only the raw-rate bar for wide/primary."""
    keys = SPECTRAL_SUMMARY_MODELS
    y = np.arange(len(keys))
    wide_primary = np.asarray([key == "wide_primary" for key in keys])
    colors = ["#606060" if key == "M0" else "#177B91" if key == "wide_primary" else "#37649C"
              for key in keys]
    values = {
        (combination, rate): [macro.get((key, combination, rate), np.nan) for key in keys]
        for combination, _ in CROP_COMBINATIONS for rate, _ in CROP_RATES
    }
    maximum = max((value for column in values.values() for value in column if np.isfinite(value)), default=0)
    figure, axes = plt.subplots(1, len(CROP_COMBINATIONS), figsize=(15.6, 7.1),
                               sharex=True, sharey=True, layout="constrained")
    figure.get_layout_engine().set(rect=(0, 0.17, 1, 0.77))
    for axis, (combination, label) in zip(axes, CROP_COMBINATIONS):
        for i, (rate, _) in enumerate(CROP_RATES):
            visible = np.ones(len(keys), dtype=bool) if rate == "raw" else ~wide_primary
            positions = y[visible] + np.where(wide_primary[visible], 0.0, (i - 0.5) * 0.35)
            rates = np.asarray(values[combination, rate])[visible]
            bar_colors = [color for color, keep in zip(colors, visible) if keep]
            bars = axis.barh(
                positions, rates, height=0.31, edgecolor=bar_colors,
                color=bar_colors if rate == "raw" else "white",
                hatch=None if rate == "raw" else "//", linewidth=0.9,
            )
            axis.bar_label(
                bars, [_percent_label(value).removesuffix(" %") if np.isfinite(value) else ""
                       for value in rates], padding=4, fontsize=11,
            )
            for position, value in zip(positions, rates):
                if not np.isfinite(value):
                    axis.annotate("N/E", (0, position), xytext=(4, 0),
                                  textcoords="offset points", va="center", fontsize=11)
        axis.set_title(label, fontsize=17, fontweight="bold", pad=9)
        axis.set(xlim=(0, max(1.0, maximum * 1.18)))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        _style_validation_axis(axis, "x")
    axes[0].set_yticks(y, [CROP_MODELS[key][0] for key in keys])
    axes[0].invert_yaxis()
    figure.suptitle("Erreur de prédiction selon la variable et la combinaison AP/PA",
                    fontsize=21, fontweight="bold", y=0.985)
    figure.supxlabel("MARE moyen par patient (%)", fontsize=15, y=0.117)
    figure.legend(
        handles=[
            Patch(facecolor="#606060", edgecolor="#606060", label="Photopeak brut"),
            Patch(facecolor="white", edgecolor="#606060", hatch="//", label="Photopeak après TEW"),
        ],
        title="Taux utilisé pour calculer l’activité", title_fontsize=12,
        loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=2, frameon=False, fontsize=13,
    )
    return _save(figure, path)


def plot_crop_patient_validation(
    metrics: Sequence[Mapping[str, Any]], path: Path
) -> Path:
    choices = (
        ("M1", "raw", "General / Photopeak · brut"),
        ("wide_primary", "tew", WIDE_PRIMARY_LABEL),
    )
    by_key = {
        (row["patient_id"], row["model"], row["rate_mode"]): row
        for row in metrics if row["combination"] == "gm_pixel"
    }
    cycles = {patient: row["first_cycle"] for (patient, _, _), row in by_key.items()}
    patients = sorted(cycles, key=lambda patient: figure_layout.patient_cycle_sort_key(patient, cycles[patient]))
    figure, axis = plt.subplots(figsize=(10.5, 5.6), layout="constrained")
    x = np.arange(len(patients))
    colors = [wide.CYCLE_COLORS.get((patient, cycles[patient]), "#444444") for patient in patients]
    displayed = []
    for index, (model, rate, label) in enumerate(choices):
        values = [float(by_key.get((patient, model, rate), {}).get("mare_percent", np.nan))
                  for patient in patients]
        displayed.extend(value for value in values if np.isfinite(value))
        bars = axis.bar(
            x + (index - 0.5) * 0.35, values, width=0.35, edgecolor=colors,
            facecolor=colors if index == 0 else "white",
            hatch=None if index == 0 else "//", linewidth=1.6, label=label,
        )
        axis.bar_label(bars, [_percent_label(value) if np.isfinite(value) else ""
                              for value in values], padding=5, fontsize=13)
    axis.set_ylim(0, max(max(displayed, default=0.0) * 1.21, 1.0))
    axis.set_ylabel("MARE par patient (%)", fontsize=16)
    axis.set_xticks(x, [patient.upper() for patient in patients])
    _style_validation_axis(axis, "y")
    axis.set_title("Crop • GM pixel • Un patient entier laissé de côté", fontsize=16, pad=10)
    figure.legend(
        [Patch(facecolor="#444444"), Patch(facecolor="white", edgecolor="#444444", hatch="//")],
        [label for _, _, label in choices], loc="outside lower center",
        ncol=2, frameon=False, fontsize=12,
    )
    figure.suptitle("Erreur des deux approches chez chaque patient", fontsize=22, fontweight="bold")
    return _save(figure, path)


def _crop_mare_matrix(
    macro: Mapping[tuple[str, str, str], float], rate: str
) -> tuple[tuple[str, ...], np.ndarray]:
    models = tuple(model for family in CROP_MODEL_FAMILIES for model in family)
    return models, np.array([
        [macro.get((model, combination, rate), np.nan) for combination, _ in CROP_COMBINATIONS]
        for model in models
    ])


def _crop_mare_scale_max(macro: Mapping[tuple[str, str, str], float]) -> float:
    # Use the same scale in the individual and combined exports.
    all_values = np.concatenate([_crop_mare_matrix(macro, key)[1].ravel() for key, _ in CROP_RATES])
    return max(5.0, 5.0 * math.ceil(max(all_values[np.isfinite(all_values)], default=0.0) / 5.0))


def _draw_crop_mare_matrix(
    axis: plt.Axes, models: Sequence[str], values: np.ndarray, scale_max: float,
) -> AxesImage:
    palette = plt.get_cmap("Blues").copy()
    palette.set_bad("#e6e6e6")
    heatmap = axis.imshow(np.ma.masked_invalid(values), cmap=palette, vmin=0, vmax=scale_max,
                          interpolation="nearest", aspect="auto")
    column_min = [
        min(column[np.isfinite(column)], default=np.nan) for column in values.T
    ]
    for (row, column), value in np.ndenumerate(values):
        best = np.isfinite(value) and value == column_min[column]
        axis.text(
            column, row, f"{value:.1f}".replace(".", ",") if np.isfinite(value) else "N/E",
            ha="center", va="center", fontsize=12, fontweight="bold" if best else "normal",
            color="white" if np.isfinite(value) and value / scale_max >= 0.65 else "#111111",
        )
    for boundary in np.cumsum([len(family) for family in CROP_MODEL_FAMILIES])[:-1]:
        axis.axhline(boundary - 0.5, color="white", linewidth=2.4)
    axis.set_yticks(range(len(models)), [CROP_MODELS[model][0] for model in models], fontsize=12)
    axis.set_xticks(range(len(CROP_COMBINATIONS)), [label for _, label in CROP_COMBINATIONS], fontsize=13)
    axis.tick_params(axis="both", length=0, pad=7)
    axis.spines[:].set_visible(False)
    return heatmap


def plot_crop_mare_matrix(
    macro: Mapping[tuple[str, str, str], float], rate: str, path: Path,
) -> Path:
    models, values = _crop_mare_matrix(macro, rate)
    figure, axis = plt.subplots(figsize=(10.4, 11.6), layout="constrained")
    figure.get_layout_engine().set(rect=(0, 0.045, 1, 0.955))
    heatmap = _draw_crop_mare_matrix(axis, models, values, _crop_mare_scale_max(macro))
    figure.text(0.5, 0.02, f"Taux utilisé pour calculer l’activité : {dict(CROP_RATES)[rate]}",
                ha="center", va="center", fontsize=13)
    colorbar = figure.colorbar(heatmap, ax=axis, pad=0.025, fraction=0.045)
    colorbar.set_label("MARE moyen par patient (%)", fontsize=15)
    colorbar.ax.tick_params(labelsize=12)
    figure.suptitle("Performance des variables selon la combinaison AP/PA", fontsize=21, fontweight="bold")
    return _save(figure, path)


def plot_crop_mare_matrices_side_by_side(
    macro: Mapping[tuple[str, str, str], float], path: Path,
) -> Path:
    scale_max = _crop_mare_scale_max(macro)
    figure, (raw_axis, tew_axis) = plt.subplots(
        1, 2, figsize=(15.0, 11.6), sharey=True, layout="constrained",
    )
    figure.get_layout_engine().set(wspace=0.04)
    for axis, (rate, label) in zip((raw_axis, tew_axis), CROP_RATES):
        models, values = _crop_mare_matrix(macro, rate)
        heatmap = _draw_crop_mare_matrix(axis, models, values, scale_max)
        axis.set_xlabel(f"Taux utilisé : {label}", fontsize=14, fontweight="bold", labelpad=12)
    tew_axis.tick_params(labelleft=False)
    colorbar = figure.colorbar(heatmap, ax=[raw_axis, tew_axis], pad=0.022, fraction=0.035, shrink=0.75)
    colorbar.set_label("MARE moyen par patient (%)", fontsize=15)
    colorbar.ax.tick_params(labelsize=12)
    figure.suptitle("Performance des variables sur le même crop",
                    fontsize=22, fontweight="bold")
    return _save(figure, path)


def plot_crop_tew_mare_by_patient(
    metrics: Sequence[Mapping[str, Any]], path: Path,
) -> Path:
    models = ("M0", "M1", "M6", "M7", "wide_photopeak", "wide_primary")
    selected = {
        (row["patient_id"], row["model"]): row for row in metrics
        if row["combination"] == "gm_pixel" and row["rate_mode"] == "tew"
        and row["model"] in models
    }
    cycles = {patient: row["first_cycle"] for (patient, _), row in selected.items()}
    patients = sorted(cycles, key=lambda patient: figure_layout.patient_cycle_sort_key(patient, cycles[patient]))
    values = [
        [float(selected.get((patient, model), {}).get("mare_percent", np.nan)) for model in models]
        for patient in patients
    ]
    max_value = max((value for panel in values for value in panel if np.isfinite(value)), default=0.0)
    figure, axes = plt.subplots(
        1, len(patients), figsize=(max(10.5, 3.3 * len(patients) + 1.5), 5.7),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )
    y = np.arange(len(models))
    for axis, patient, patient_values in zip(axes[0], patients, values):
        color = wide.CYCLE_COLORS.get((patient, cycles[patient]), "#444444")
        bars = axis.barh(y, patient_values, height=0.61, color=["#606060", *[color] * (len(models) - 1)])
        axis.bar_label(bars, [_percent_label(value) if np.isfinite(value) else "N/E" for value in patient_values],
                       padding=4, fontsize=12)
        axis.set_title(patient.upper(), fontsize=16, fontweight="bold")
        axis.set_xlabel("MARE (%)", fontsize=15)
        _style_validation_axis(axis, "x")
    axes[0, 0].set_yticks(y, [CROP_MODELS[model][0] for model in models])
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlim(0, max(1.0, max_value * 1.28))
    figure.suptitle("Erreur par patient laissé de côté selon la variable\nCrop • GM pixel • TEW",
                    fontsize=21, fontweight="bold")
    return _save(figure, path)


def plot_crop_activity_by_variable(
    predictions: Sequence[Mapping[str, Any]],
    macro: Mapping[tuple[str, str, str], float], path: Path,
    *, logarithmic: bool = True,
) -> Path:
    models = ("M1", "M7", "wide_primary")
    rate = "raw"
    selected = [
        row for row in predictions
        if row["model"] in models and row["combination"] == "gm_pixel" and row["rate_mode"] == rate
    ]
    activities = [
        float(row[field]) / 1000.0 for row in selected
        for field in ("reference_activity_mbq", "predicted_activity_mbq")
    ]
    # Use the same limits on both axes and all panels in each version.
    lower = min(activities, default=0.1) / 1.16 if logarithmic else 0.0
    upper = max(activities, default=10.0) * (1.16 if logarithmic else 1.06)
    cycles = sorted(
        {(row["patient_id"], row["cycle_id"]) for row in selected},
        key=lambda pair: figure_layout.patient_cycle_sort_key(*pair),
    )
    figure, axes = plt.subplots(1, 3, figsize=(13.8, 6.45), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.07, right=0.985, bottom=0.225, top=0.795, wspace=0.14)
    handles = [
        Line2D([], [], linestyle="none", marker="o", color=wide.CYCLE_COLORS.get((patient, cycle), "#444444"),
               markersize=8, label=wide._cycle_label(patient, cycle))
        for patient, cycle in cycles
    ]
    ticks = [
        10.0**power * step for power in range(-4, 5) for step in (1, 2, 5)
        if lower < 10.0**power * step < upper
    ] if logarithmic else []
    for axis, model in zip(axes, models):
        if logarithmic:
            axis.set_xscale("log")
            axis.set_yscale("log")
        axis.plot([lower, upper], [lower, upper], "--", color="#555555", linewidth=1.25)
        for patient, cycle in cycles:
            items = [row for row in selected if
                     (row["model"], row["patient_id"], row["cycle_id"]) == (model, patient, cycle)]
            axis.scatter(
                [float(row["reference_activity_mbq"]) / 1000.0 for row in items],
                [float(row["predicted_activity_mbq"]) / 1000.0 for row in items],
                color=wide.CYCLE_COLORS.get((patient, cycle), "#444444"),
                s=55, edgecolors="white", linewidth=0.5, zorder=3,
            )
        score = macro.get((model, "gm_pixel", rate))
        metric = f"MARE : {_percent_label(score)}" if score is not None else "MARE non estimable"
        axis.set_title(f"{CROP_MODELS[model][0]}\n{metric}", fontsize=15, fontweight="bold")
        axis.set_aspect("equal", adjustable="box")
        axis.set(xlim=(lower, upper), ylim=(lower, upper))
        if ticks:
            labels = [f"{value:g}".replace(".", ",") for value in ticks]
            axis.set_xticks(ticks, labels)
            axis.set_yticks(ticks, labels)
        if logarithmic:
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.yaxis.set_minor_formatter(NullFormatter())
        else:
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        _style_validation_axis(axis, "both")
    scale_label = " (log)" if logarithmic else ""
    axes[0].set_ylabel(f"Activité prédite (GBq){scale_label}", fontsize=15)
    figure.supxlabel(f"Activité de référence Q/SPECT (GBq){scale_label}", fontsize=15, y=0.115)
    if handles:
        figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025),
                      ncol=min(len(handles), 5), fontsize=12, frameon=False,
                      title="Taux utilisé pour calculer l’activité : photopeak brut", title_fontsize=12)
    figure.suptitle("Activités prédites chez les patients laissés de côté", y=0.98,
                    fontsize=21, fontweight="bold")
    figure.text(0.5, 0.915, "Crop • GM pixel",
                ha="center", va="center", fontsize=16)
    return _save(figure, path)


def write_crop_validation(
    rows: Sequence[Mapping[str, Any]], output_dir: Path
) -> dict[str, Path]:
    output_dir = output_dir / "validation_interpatient_crop"
    metrics, predictions = evaluate_crop_holdout(rows)
    macro = _macro_mare(metrics)
    outputs = {
        "crop_fold_metrics": _write_csv(output_dir / "metriques_par_patient.csv", metrics),
        "crop_predictions": _write_csv(output_dir / "predictions_par_acquisition.csv", predictions),
        "crop_macro_mare": _write_csv(output_dir / "mare_moyen_par_patient.csv", [
            {"model": model, "label": CROP_MODELS[model][0], "combination": combination,
             "rate_mode": rate_mode, "mare_macro_percent": mare}
            for (model, combination, rate_mode), mare in macro.items()
        ]),
        "crop_variables": plot_crop_variable_validation(macro, output_dir / "01_variables_spectrales.png"),
        "crop_modes": plot_crop_count_mode_validation(macro, output_dir / "02_brut_vs_tew_par_combinaison.png"),
        "crop_patients": plot_crop_patient_validation(metrics, output_dir / "03_erreur_par_patient.png"),
        "crop_matrix_raw": plot_crop_mare_matrix(macro, "raw", output_dir / "04_performance_variables_brut.png"),
        "crop_matrix_tew": plot_crop_mare_matrix(macro, "tew", output_dir / "05_performance_variables_tew.png"),
        "crop_patient_variables": plot_crop_tew_mare_by_patient(
            metrics, output_dir / "06_performance_variables_par_patient.png",
        ),
        "crop_activity_variables": plot_crop_activity_by_variable(
            predictions, macro, output_dir / "07_activites_predites_par_variable.png",
        ),
        "crop_activity_variables_linear": plot_crop_activity_by_variable(
            predictions, macro, output_dir / "08_activites_predites_par_variable_lineaire.png",
            logarithmic=False,
        ),
        "crop_matrix_combined": plot_crop_mare_matrices_side_by_side(
            macro, output_dir / "09_performance_variables_brut_et_tew.png",
        ),
        "crop_spectral_summary": plot_crop_spectral_summary(macro, output_dir / SPECTRAL_SUMMARY_FILENAME),
    }
    report = output_dir / "methodologie.txt"
    report.write_text(
        "Validation interpatient sur crop\n"
        "=============================\n\n"
        "Les six modes croisés utilisent les mêmes acquisitions : deux taux (photopeak brut ou primaire TEW),\n"
        "trois combinaisons (GM pixel, GM globale, AP+PA), un crop guidé par Q/SPECT.\n"
        "Taux R = comptes combinés / dwell local × DTCF global, comme dans v3 sur crop.\n"
        "Les activités Q/SPECT sont ramenées à l’heure du planaire par décroissance physique.\n\n"
        "Cible S = R / A_QSPECT, activité prédite = R / S_prédite.\n"
        "Régression OLS sur log(S), avec intercept et prédicteurs spécifiés dans CROP_MODELS.\n"
        "M0 utilise la moyenne de S à l’entraînement et M0b ajuste R sur A avec origine imposée.\n"
        "Toutes les acquisitions du patient de test sont exclues de l’ajustement.\n"
        "MARE par patient : moyenne de |A_prédite / A_QSPECT − 1| × 100, sans J0 de calibration du test.\n"
        "Le MARE macro donne le même poids à chaque patient. Biais : moyenne des erreurs signées.\n\n"
        "Figures 04 et 05 : mêmes variables, ordre et échelle de couleurs; le minimum de chaque\n"
        "colonne est en gras. N/E = au moins un patient ne peut pas être évalué dans ce mode.\n"
        "Figure 09 : mêmes matrices 04 et 05 côte à côte, avec une échelle de couleurs commune.\n"
        "Figure 10 : sélection de variables de la figure 01 et Large spectre / photopeak brut,\n"
        f"comparées sur le même crop. Pour {WIDE_PRIMARY_LABEL}, seul le taux\n"
        "du photopeak brut est affiché; les résultats complets restent dans la figure 09.\n"
        "Figure 06 : GM pixel et taux du photopeak après TEW.\n"
        "Figures 07 et 08 : GM pixel et taux du photopeak brut pour les trois variables.\n"
        "Figure 07 : le MARE reste une moyenne par patient; les deux axes sont logarithmiques\n"
        "pour rendre visibles les écarts relatifs même à faible activité. La figure 08 présente\n"
        "les mêmes prédictions et la même métrique avec des axes linéaires.\n\n"
        "Ratios M1–M8 et Lower/General : densités par keV après agrégation spatiale; aucun ratio pixel à pixel.\n"
        f"{WIDE_PRIMARY_LABEL} : log de la somme des comptes des quatre fenêtres brutes,\n"
        "divisée par les comptes du photopeak après TEW, sans pondérer par la largeur des fenêtres.\n"
        "L’asymétrie est |log(Lower/General)_AP − log(Lower/General)_PA|.\n"
        "L’accord GM est log(GM pixel / GM globale) pour le photopeak du même crop.\n\n"
        "Ces comparaisons sont exploratoires : le choix des candidats reste à confirmer sur de nouveaux patients.\n"
        "Les prédicteurs peuvent partager des comptes avec la cible S. Le crop guidé par Q/SPECT n’est\n"
        "pas un pipeline autonome en planaire; ce test ne démontre pas une correction d’atténuation isolée.\n",
        encoding="utf-8",
    )
    outputs["crop_methodology"] = report
    return outputs


def run_analysis(
    output_dir: Path = OUTPUT_DIR, master_table: Path = MASTER_TABLE, *, validation_only: bool = False,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    master_rows = _read_csv(master_table)
    if validation_only:
        return write_crop_validation(build_variable_rows(master_rows, {}), output_dir)
    datasets, _inventory = generalized.discover_dataset_specs(minimum_pairs=2)
    _header_rows, body = wide.qspect_header_inventory(datasets)
    rows = build_variable_rows(master_rows, body)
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
    outputs.update(write_complementary_time_plots(rows, output_dir))
    outputs.update(write_crop_validation(rows, output_dir))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--master-table", type=Path, default=MASTER_TABLE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--validation-only", action="store_true", help="Generate only the crop-validation outputs.")
    group.add_argument("--complementary-time-only", action="store_true", help="Generate only the added predictor time series.")
    group.add_argument("--spectral-summary-only", action="store_true",
                       help="Render the spectral summary from the existing patient-mean MARE table.")
    args = parser.parse_args()
    if args.spectral_summary_only:
        out = args.output_dir / "validation_interpatient_crop"
        macro = {
            (row["model"], row["combination"], row["rate_mode"]): float(row["mare_macro_percent"])
            for row in _read_csv(out / "mare_moyen_par_patient.csv")
        }
        print(f"crop_spectral_summary: {plot_crop_spectral_summary(macro, out / SPECTRAL_SUMMARY_FILENAME)}")
        return
    outputs = (
        write_complementary_time_plots(build_variable_rows(_read_csv(args.master_table), {}), args.output_dir)
        if args.complementary_time_only
        else run_analysis(args.output_dir, args.master_table, validation_only=args.validation_only)
    )
    for label, path in outputs.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
