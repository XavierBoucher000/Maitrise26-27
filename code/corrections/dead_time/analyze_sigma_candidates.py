"""Audit shortlisted Gaussian DTCF widths by FOV and after CTAC."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from core import figure_layout, planar_processing, study_layout
from corrections.ct_attenuation import ct_attenuation_correction as ctac
from corrections.dead_time import dtcf_densite_empreinte as line
from corrections.dead_time.compare_density_methods import (
    DECIMAL, ctac_factors, make_gaussian_images, matched_crop,
)
from corrections.dead_time.density_regional_metrics import fov_shares, measure_regions
from corrections.dead_time.generate_planar_dead_time_report import CYCLE_COLORS, MONTH_NAMES_FR

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


CANDIDATES = {"gaussienne_14": 14, "gaussienne_15": 15, "gaussienne_20": 20}
MARKERS = {"gaussienne_14": "o", "gaussienne_15": "s", "gaussienne_20": "^", "siemens": "D"}


def native_deltas(observed: np.ndarray, corrected: np.ndarray, share: np.ndarray,
                  native: float) -> tuple[float, float]:
    """Report DTCF gain differences with the standard allocation and without overlap."""
    def delta(weights: np.ndarray) -> float:
        before = np.einsum("ij,i->", observed, weights)
        if before <= 0:
            return np.nan
        after = np.einsum("ij,i->", corrected, weights)
        return float(100 * (after / before - native))

    return delta(share), delta((share == 1).astype(float))


def analyze_cycle(dataset: study_layout.CycleDataset, qc: list[str], *,
                  candidates: dict[str, float] | None = None,
                  ) -> tuple[list[dict], list[dict], list[dict]]:
    candidates = CANDIDATES if candidates is None else candidates
    rows, messages = line.analyze_cycle(
        dataset.planar_dir, dataset.qspect_dir, dataset.patient, dataset.cycle,
        aperture_mm=planar_processing.DETECTOR_LONGITUDINAL_FOV_MM,
        tau_us=planar_processing.DEAD_TIME_TAU_US, offset_mm=0,
    )
    qc.extend(f"{dataset.patient} {dataset.cycle} : {msg}" for msg in messages)
    acquisitions, regional, totals = [], [], []
    for row in rows:
        if "reference" not in row:
            continue
        support = matched_crop(row, make_gaussian_images(row, candidates))
        if support is None:
            qc.append(f"{dataset.patient} {dataset.cycle} {row['label']} : couverture Siemens incomplète.")
            continue
        observed, images, first = support
        ref = row["reference"]
        native = {int(f["fov"].scan_index): float(factor)
                  for f, factor in zip(ref["mapped_fovs"], ref["dtcf_values"], strict=True)}
        if set(native) != {1, 2, 3}:
            qc.append(f"{dataset.patient} {dataset.cycle} {row['label']} : trois FOV requis.")
            continue
        identity = {"patient": dataset.patient, "cycle": dataset.cycle,
                    "date": row["date"].isoformat(), "jour": row["label"]}
        shares = fov_shares(ref, first, observed.shape[0])
        try:
            weights, ct_series = ctac_factors(dataset, row, observed)
        except (ValueError, OSError, RuntimeError) as error:
            weights, ct_series = None, ""
            qc.append(f"{dataset.patient} {dataset.cycle} {row['label']} : CTAC indisponible : {error}")
        dwell = row["timing"].local_dwell_time_s
        records, _ = measure_regions(observed, images, ref, first, None, weights, dwell)
        acquisitions.append(identity)
        for rec in records:
            method, field = rec["methode"], rec["fov"]
            if field is not None:
                delta, exclusive = native_deltas(observed, images[method], shares[field], native[field])
                regional.append({**identity, "fov": field, "methode": method,
                                 "sigma_cm": candidates.get(method), "dtcf_siemens_origine": native[field],
                                 "dtcf_effectif": 1 + rec["gain_comptes_pct"] / 100,
                                 "ecart_vs_siemens_origine_pp": delta,
                                 "ecart_vs_siemens_origine_sans_chevauchement_pp": exclusive,
                                 "ecart_vs_carte_siemens_pp": rec["ecart_gain_comptes_vs_siemens_pp"]})
            else:
                totals.append({**identity, "serie_ct": ct_series, "crop_debut": first,
                               "crop_fin": first + observed.shape[0], "dwell_s": dwell,
                               "sigma_cm": candidates.get(method), **rec,
                               "effet_ctac_sur_gain_pp": rec["gain_activite_pct"] - rec["gain_comptes_pct"]})
    return acquisitions, regional, totals


def lookup_key(r: dict) -> tuple[str, str, str]:
    return r["patient"], r["cycle"], r["date"]


def plot_acquisitions(acquisitions: list[dict], panels: list[tuple[str, str, str, list[dict]]],
                      methods: tuple[str, ...], title: str, out: Path,
                      *, centered: bool = False) -> None:
    fig, axes = plt.subplots(len(panels), 1, sharex=True, squeeze=False,
                             figsize=(13.0, 2.2 * len(panels) + 2.0))
    axes = axes[:, 0]
    x = []
    spans: list[tuple[tuple[str, str], list[float]]] = []
    gap = 0.55
    for i, row in enumerate(acquisitions):
        key = row["patient"], row["cycle"]
        if not spans or key != spans[-1][0]:
            spans.append((key, []))
        x.append(i + gap * (len(spans) - 1))
        spans[-1][1].append(x[-1])
    x = np.array(x)
    colors = [CYCLE_COLORS.get((r["patient"], r["cycle"]), "#444444") for r in acquisitions]
    offsets = np.linspace(-0.24, 0.24, len(methods))
    for ax, (panel_title, ylabel, field, records) in zip(axes, panels):
        lookup = {(lookup_key(r), r["methode"]): r[field] for r in records}
        values = np.array([[lookup.get((lookup_key(r), method), np.nan)
                             for r in acquisitions] for method in methods])
        for i, method in enumerate(methods):
            ok = np.isfinite(values[i])
            ax.scatter(x[ok] + offsets[i], values[i, ok], marker=MARKERS[method],
                       c=np.asarray(colors)[ok] if method != "siemens" else "#5C5C5C",
                       edgecolors="white", linewidths=0.55, s=55, zorder=3)
        for (_, locations), (_, following) in zip(spans[:-1], spans[1:]):
            ax.axvline(0.5 * (locations[-1] + following[0]), color="#D0D0D0", lw=0.9, zorder=0)
        ax.axhline(0, color="#5C5C5C", lw=1, zorder=1)
        if centered:
            bound = max(0.1, 1.13 * np.nanmax(np.abs(values)))
            ax.set_ylim(-bound, bound)
        ax.set_title(panel_title, fontsize=16, fontweight="bold", loc="left")
        ax.set_xlim(x[0] - 0.65, x[-1] + 0.65)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.grid(axis="y", alpha=0.20, zorder=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(DECIMAL)
        ax.tick_params(labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    if centered:
        limit = max(ax.get_ylim()[1] for ax in axes)
        for ax in axes:
            ax.set_ylim(-limit, limit)
    axes[-1].set_xticks(x, [r["jour"] for r in acquisitions])
    for tick, row in zip(axes[-1].get_xticklabels(), acquisitions):
        if row["jour"] == "J0":
            tick.set_fontweight("bold")
    for (patient, cycle), locations in spans:
        month = cycle[5:7]
        label = f"{patient.upper()} {MONTH_NAMES_FR.get(month, month)} {cycle[:4]}"
        axes[-1].text(np.mean(locations), -0.24, label,
                      transform=axes[-1].get_xaxis_transform(), ha="center", va="top",
                      fontsize=11, fontweight="bold",
                      color=CYCLE_COLORS.get((patient, cycle), "#444444"))
    handles = [
        Line2D([], [], color="#444444", marker=MARKERS[m], linestyle="none", markersize=7,
               label="Siemens par FOV" if m == "siemens" else f"σ = {CANDIDATES[m]} cm")
        for m in methods
    ]
    fig.suptitle(title, fontsize=21, fontweight="bold", y=0.98)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               fontsize=12, frameon=False, ncol=len(handles))
    fig.subplots_adjust(left=0.095, right=0.98, top=0.80 if len(panels) == 2 else 0.86,
                        bottom=0.15, hspace=0.41)
    line._save(fig, out)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    all_acquisitions, all_fields, all_totals, qc = [], [], [], []
    for dataset in study_layout.discover_cycles():
        acquisitions, regions, totals = analyze_cycle(dataset, qc)
        all_acquisitions.extend(acquisitions)
        all_fields.extend(regions)
        all_totals.extend(totals)
        print(f"{dataset.patient} {dataset.cycle} : {len(acquisitions)} acquisitions", flush=True)
    if not all_acquisitions:
        raise ValueError("Aucune acquisition appariée avec trois DTCF Siemens.")
    out = figure_layout.analysis_dir(line.__file__) / "comparaison_methodes" / "shared" / "sigma_14_15_20"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "ecarts_par_fov.csv", all_fields)
    write_csv(out / "gains_apres_ctac.csv", all_totals)
    plot_acquisitions(
        all_acquisitions,
        [(f"FOV {i}", "Écart (points de %)", "ecart_vs_siemens_origine_pp",
          [r for r in all_fields if r["fov"] == i])
         for i in (1, 2, 3)],
        tuple(CANDIDATES), "Écart signé aux DTCF Siemens par acquisition",
        out / "01_ecarts_signes_par_fov.png", centered=True,
    )
    complete = {lookup_key(r) for r in all_totals if r["methode"] == "siemens"
                and np.isfinite(r["gain_activite_pct"])}
    if complete:
        ct_acquisitions = [r for r in all_acquisitions if lookup_key(r) in complete]
        plot_acquisitions(
            ct_acquisitions,
            [("Gain sur l’activité après CTAC", "Gain (%)", "gain_activite_pct", all_totals),
             ("Gain d’activité moins gain de comptes", "Écart (points de %)",
              "effet_ctac_sur_gain_pp", all_totals)],
            ("siemens", *CANDIDATES), "Effet de σ sur l’activité estimée après CTAC",
            out / "02_effet_ctac_sur_activite.png",
        )
    (out / "methodologie.txt").write_text("\n".join([
        f"{len(all_acquisitions)} acquisitions appariées. CTAC exploitable : {len(complete)}.",
        "Le J0 correspond à la première acquisition planaire datée du cycle.",
        "Écart positif : correction supérieure au DTCF Siemens d’origine dans le FOV.",
        "Le DTCF effectif est le rapport des comptes corrigés aux comptes sans DTCF, après TEW et GM pixel.",
        "Les lignes de chevauchement sont divisées à parts égales; le CSV donne aussi le résultat hors chevauchement.",
        "Même crop et même carte CTAC pour Siemens et tous les sigmas.",
        f"CT du même jour, méthode {ctac.DEFAULT_CT_CONVERSION_METHOD}, sensibilité identique.",
        "Le gain d’activité est relatif à l’activité après CTAC sans DTCF.",
        "Le gain de comptes est relatif aux comptes sans CTAC ni DTCF.",
        "La différence des deux gains est exprimée en points de pourcentage.",
        "L’activité est celle estimée sur le crop, pas sur le corps entier. Aucun étalonnage sur Q/SPECT.",
        *qc, "",
    ]), encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    main()
